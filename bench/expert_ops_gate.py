"""Independent CPU expert activation and real down-projection controls."""
from array import array
import argparse,ctypes,hashlib,json,math,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    gate_path=Path(__file__).resolve();work=gate_path.parent
    if not (work/'faie_expert_ops.py').exists():work=work.parent/'engine'/'ds41'
    sys.path.insert(0,str(work))
    from faie_expert_ops import ExpertActivation,ExpertDown
    from faie_tensor_store import TensorStore
    sys.path.insert(0,r'E:\ABU\FAIE2\engine\ds41')
    from st import Master
    rng=np.random.default_rng(1987)
    report={'component':'Original expert activation and unrounded down-projection only',
      'sha256':{n:hashlib.sha256((gate_path if n=='expert_ops_gate.py' else work/n).read_bytes()).hexdigest() for n in ['faie_expert_ops.cu','faie_expert_ops.py','faie_expert_ops.dll','expert_ops_gate.py']},
      'acceptance':'Activation: BF16 output of independent Torch SiLU/clamp/weight arithmetic; interval tolerance 2e-5 relative plus 1e-7 absolute before BF16 rounding. Down: FP64 dot of CPU-quantized activations within conservative FP32 reduction bound. Deterministic repeats and no premature BF16 store.',
      'cases':[],'all_pass':False,'full_moe_or_generation':False}
    def record(name,**fields):report['cases'].append({'name':name,'pass':True,**fields})
    def ar(x):return array('f',np.asarray(x,dtype=np.float32).flatten())
    def reject(name,kind,fn):
        try:fn()
        except kind:record(name)
        else:raise AssertionError('Expected rejection '+name)
    def aq(x):
        x=torch.tensor(x,dtype=torch.float32);b=x.reshape(-1,32)
        s=(b.abs().amax(-1,keepdim=True).clamp_min(1e-4)/448).log2().ceil().exp2()
        return ((b/s).clamp(-448,448).to(torch.float8_e4m3fn).float()*s).reshape(x.shape).numpy()
    with a.out.open('x',encoding='utf8') as output:
        try:
            for columns,vectors in [(32,1),(64,8),(2304,3)]:
                g=torch.from_numpy(rng.normal(0,15,(vectors,columns)).astype(np.float32)).bfloat16().float()
                u=torch.from_numpy(rng.normal(0,15,(vectors,columns)).astype(np.float32)).bfloat16().float()
                g.flatten()[:8]=torch.tensor([-1000,-100,-10,-0.,0.,9.99,10,1000])
                with ExpertActivation(columns,vectors) as op:
                    budget=op.allocated_bytes()
                    assert budget==(2*columns+1)*vectors*4
                    record('Exact bounded activation storage '+str(columns),device_buffer_bytes=budget)
                    for weighted in (False,True):
                        r=torch.linspace(0,1.5,vectors) if weighted else None
                        precise=F.silu(g.clamp(max=10))*u.clamp(-10,10)
                        if r is not None:precise=precise*r[:,None]
                        expected=precise.bfloat16().float().numpy()
                        result=op.process(ar(g),ar(u),vectors,None if r is None else ar(r))
                        observed=np.asarray(result).reshape(expected.shape)
                        tol=precise.abs()*2e-5+1e-7
                        lower=(precise-tol).bfloat16().float().numpy();upper=(precise+tol).bfloat16().float().numpy()
                        assert np.all((observed>=lower)&(observed<=upper))
                        assert op.process(ar(g),ar(u),vectors,None if r is None else ar(r)).tobytes()==result.tobytes()
                        assert op.allocated_bytes()==budget
                        record('SwiGLU clipped/routed '+str((columns,vectors,weighted)),bf16_exact=float(np.mean(observed==expected)),device_buffer_bytes=budget)
                    reject('Wrong activation length '+str(columns),ValueError,lambda:op.process(ar([1]),ar(u),vectors))
                    reject('Negative route '+str(columns),ValueError,lambda:op.process(ar(g),ar(u),vectors,ar([-1]*vectors)))
                    reject('Nonfinite clip '+str(columns),ValueError,lambda:op.process(ar(g),ar(u),vectors,limit=float('inf')))
                    reject('F32 overflow clip '+str(columns),ValueError,lambda:op.process(ar(g),ar(u),vectors,limit=1e100))
                    reject('Zero vector count '+str(columns),ValueError,lambda:op.process(ar(g),ar(u),0))
                reject('Closed activation '+str(columns),RuntimeError,lambda:op.process(ar(g),ar(u),vectors))
            with ExpertActivation(64,2) as op:
                handle=ctypes.c_void_p(123)
                assert op.create(1,8193,1,ctypes.byref(handle))==-3 and not handle.value
                record('Native activation rejects oversized capacity and clears handle')
                source=(ctypes.c_float*128)();target=(ctypes.c_float*128)()
                assert op.activation_fn(op.handle,source,source,None,target,127,64,2,10.)==-3
                assert op.activation_fn(op.handle,source,source,None,target,128,32,2,10.)==-3
                assert op.activation_fn(op.handle,source,source,None,target,128,64,2,float('nan'))==-3
                record('Native activation rejects shape/count/nonfinite clipping')
            master=Path(r'G:\Models\DeepSeek-V4.1-Flash-1017');store=TensorStore(master);cpu=Master(str(master))
            for prefix,quant in [('layers.0.ffn.experts.7.','fp4-e2m1'),('layers.0.ffn.shared_experts.',None)]:
                name=prefix+'w2.weight';ids=[0,1,31,32,5119];rows=np.array(ids)
                shape=cpu.shape(name);columns=shape[1]*(2 if quant else 1)
                raw=cpu.rows(name,rows).copy().view(np.uint8)
                if quant:
                    table=np.array([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6],dtype=np.float32)
                    weights=np.stack((table[raw&15],table[raw>>4]),-1).reshape(len(ids),columns)
                else:weights=torch.from_numpy(raw).view(torch.float8_e4m3fn).float().numpy().reshape(len(ids),columns)
                scname=prefix+'w2.scale';scids=rows if quant else rows//32
                scales=cpu.rows(scname,scids).copy().view(np.uint8)
                scales=torch.from_numpy(scales).view(torch.float8_e8m0fnu).float().numpy()
                weights*=np.repeat(scales,32,-1)[:,:columns]
                x=rng.normal(0,2,(3,columns)).astype(np.float32);xq=aq(x)
                expected=xq.astype(np.float64)@weights.astype(np.float64).T
                magnitude=np.abs(xq.astype(np.float64))@np.abs(weights.astype(np.float64)).T
                n=2*math.ceil(columns/256)+10;unit=2**-24;gamma=n*unit/(1-n*unit)
                bound=np.maximum(1e-6,2*gamma*magnitude+np.finfo(np.float32).eps*np.abs(expected))
                with ExpertDown(len(ids),columns,3) as op:
                    op.load_rows(store,name,ids,quantization=quant);budget=op.allocated_bytes()
                    result=op.run(ar(x),3);actual=np.asarray(result).reshape(3,len(ids))
                    assert np.all(np.abs(actual-expected)<=bound)
                    assert op.run(ar(x),3).tobytes()==result.tobytes()
                    rounded=torch.from_numpy(actual.copy()).bfloat16().float().numpy()
                    assert np.any(actual!=rounded),'Negative control failed: no evidence against early BF16 rounding'
                    assert op.allocated_bytes()==budget
                    record('Real unrounded down '+prefix,max_abs_error=float(np.max(np.abs(actual-expected))),premature_bf16_would_differ=int(np.sum(actual!=rounded)),device_buffer_bytes=budget)
            report['all_pass']=True
        except Exception as error:report['error']=type(error).__name__+': '+str(error);raise
        finally:json.dump(report,output,indent=2);output.flush()
    print(json.dumps({'checks':len(report['cases']),'all_pass':report['all_pass']}))

if __name__=='__main__':main()
