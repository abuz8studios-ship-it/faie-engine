"""Independent BF16 router matmul, selection and real FFN-boundary controls."""
from array import array
import argparse,ctypes,hashlib,json,math,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    gate=Path(__file__).resolve();modules=gate.parent
    if not (modules/'faie_router.py').exists():modules=modules.parent/'engine/ds41'
    sys.path.insert(0,str(modules))
    from faie_router import BFloatRouter,select_routes
    from faie_tensor_store import TensorStore
    sys.path.insert(0,r'E:\ABU\FAIE2\engine\ds41')
    from st import Master
    from ds41_config import Cfg
    import ds41_ref as ref
    rng=np.random.default_rng(7341)
    report={'component':'Original BF16 router and standard-library score selection; no complete MoE',
      'sha256':{n:hashlib.sha256((gate if n=='router_gate.py' else modules/n).read_bytes()).hexdigest() for n in ['faie_router.py','faie_router.cu','faie_router.dll','router_gate.py']},
      'acceptance':'Matmul within conservative FP32 bound versus FP64. Strict selected IDs against independent Torch where no boundary ties; routing weight rtol=3e-6 atol=1e-7. Deterministic repeats, no AQ or BF16 output rounding. Tie rule lower ID explicit.',
      'cases':[],'all_pass':False}
    def ar(x):return array('f',np.asarray(x,dtype=np.float32).flatten())
    def record(name,**fields):report['cases'].append({'name':name,'pass':True,**fields})
    def reject(name,kind,fn):
        try:fn()
        except kind:record(name)
        else:raise AssertionError(name)
    def assess(name,actual,weights,x):
        expected=x.double().numpy()@weights.double().numpy().T
        magnitude=np.abs(x.double().numpy())@np.abs(weights.double().numpy()).T
        n=2*math.ceil(x.shape[-1]/256)+10;unit=2**-24;gamma=n*unit/(1-n*unit)
        bound=np.maximum(1e-6,2*gamma*magnitude+np.finfo(np.float32).eps*np.abs(expected))
        actual=np.asarray(actual).reshape(expected.shape)
        assert np.all(np.abs(actual-expected)<=bound)
        record(name,max_abs_error=float(np.max(np.abs(actual-expected))))
        return actual
    def routes(name,logits,bias,k,scale):
        expected_scores=F.softplus(logits).sqrt();idx=(expected_scores+bias).topk(k,-1).indices
        expected=expected_scores.gather(-1,idx);expected=expected/(expected.sum(-1,keepdim=True)+1e-20)*scale
        actual=select_routes(ar(logits),ar(bias),logits.shape[-1],k,scale)
        assert np.array_equal(np.array(actual.indices),idx.numpy())
        np.testing.assert_allclose(np.array(actual.weights),expected.numpy(),rtol=3e-6,atol=1e-7)
        record(name,min_selection_margin=float(min(actual.selection_margin)),max_weight_error=float(np.max(np.abs(np.array(actual.weights)-expected.numpy()))))
        return actual
    with a.out.open('x',encoding='utf8') as output:
        try:
            for rows,cols,vectors in [(7,33,1),(11,512,8)]:
                weights=torch.from_numpy(rng.normal(size=(rows,cols)).astype(np.float32)).bfloat16().float()
                x=torch.from_numpy(rng.normal(size=(vectors,cols)).astype(np.float32))
                with BFloatRouter(rows,cols,vectors) as op:
                    reject('Run before upload '+str(cols),RuntimeError,lambda:op.run(ar(x),vectors))
                    op.upload(weights.bfloat16().view(torch.uint16).numpy().tobytes(),(rows,cols));budget=op.allocated_bytes()
                    result=op.run(ar(x),vectors);assess('Synthetic BF16 router '+str(cols),result,weights,x)
                    assert op.run(ar(x),vectors).tobytes()==result.tobytes() and op.allocated_bytes()==budget
                    record('Deterministic bounded router '+str(cols),device_buffer_bytes=budget)
                    reject('Bad router upload '+str(cols),ValueError,lambda:op.upload(b'',(rows,cols)))
                    reject('Failed upload invalidates '+str(cols),RuntimeError,lambda:op.run(ar(x),vectors))
                reject('Closed router '+str(cols),RuntimeError,lambda:op.run(ar(x),vectors))
            routes('Bias changes selection but not mixture scores',torch.tensor([[-3.,0.,1.,2.,3.,4.,5.]]),torch.tensor([100.,0.,0.,0.,0.,0.,0.]),3,1.5)
            routes('Softplus extreme stable controls',torch.tensor([[-1000.,-100.,-10.,0.,10.,20.,21.,1000.]]),torch.zeros(8),3,1.5)
            tied=select_routes(ar([0]*8),ar([0]*8),8,3)
            assert tied.indices==((0,1,2),) and tied.selection_margin==(0.,)
            record('Tie policy lower expert index')
            reject('Nonfinite router score',ValueError,lambda:select_routes(ar([math.nan]*8),ar([0]*8),8,3))
            reject('Invalid top-k',ValueError,lambda:select_routes(ar([0]*8),ar([0]*8),8,9))
            master=Path(r'G:\Models\DeepSeek-V4.1-Flash-1017');store=TensorStore(master);cpu=Master(str(master))
            name='layers.0.ffn.gate.weight';weights=cpu.f32(name);bias=cpu.f32('layers.0.ffn.gate.bias');rows,cols=weights.shape
            x=torch.from_numpy(rng.normal(size=(3,cols)).astype(np.float32))
            # Capture the true first FFN input from an independent whole-forward.
            c=Cfg.load(str(master));oracle=ref.DS41.__new__(ref.DS41);oracle.c=c;oracle.log=lambda *a:None;oracle.eh=lambda ids:None
            class EmbeddingRows:
                def __getitem__(self,ids):return torch.from_numpy(cpu.rows('embed.weight',ids.numpy()).copy()).view(torch.bfloat16).float()
            oracle.w=lambda name:EmbeddingRows() if name=='embed.weight' else cpu.f32(name)
            class Captured(Exception):pass
            captured=[]
            def stop_ffn(value,layer):assert layer==0;captured.append(value);raise Captured()
            oracle.moe=stop_ffn
            try:oracle.forward(torch.tensor([0,1,270]))
            except Captured:pass
            assert len(captured)==1
            with BFloatRouter(rows,cols,3) as op:
                op.load_rows(store,name,range(rows))
                for label,values in [('synthetic',x),('real first FFN boundary',captured[0])]:
                    result=op.run(ar(values),3);actual=assess('Full real router '+label,result,weights,values)
                    expected=values@weights.T
                    chosen=routes('Actual router selection '+label,torch.from_numpy(actual.copy()),bias,6,c.route_scale)
                    independent=(F.softplus(expected).sqrt()+bias).topk(6,-1).indices.numpy()
                    assert np.array_equal(np.array(chosen.indices),independent),'Float matmul difference changed selected expert IDs'
                    assert np.any(actual!=torch.from_numpy(actual.copy()).bfloat16().float().numpy())
                    assert op.run(ar(values),3).tobytes()==result.tobytes()
                    record('Independent full matmul expert IDs and no BF16 output '+label)
            report['all_pass']=True
        except Exception as error:report['error']=type(error).__name__+': '+str(error);raise
        finally:json.dump(report,output,indent=2);output.flush()
    print(json.dumps({'checks':len(report['cases']),'all_pass':report['all_pass']}))

if __name__=='__main__':main()
