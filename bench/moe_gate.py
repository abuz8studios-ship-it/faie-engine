"""Independent complete first-MoE check on actual whole-forward FFN inputs."""
from array import array
import argparse,hashlib,json,sys,threading
from pathlib import Path
import numpy as np
import torch

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    gate=Path(__file__).resolve();modules=gate.parent
    if not (modules/'faie_moe.py').exists():modules=modules.parent/'engine/ds41'
    sys.path.insert(0,str(modules))
    from faie_moe import MoE
    sys.path.insert(0,r'E:\ABU\FAIE2\engine\ds41')
    import ds41_ref as ref
    from ds41_config import Cfg
    from st import Master
    master=Path(r'G:\Models\DeepSeek-V4.1-Flash-1017');source=Master(str(master));c=Cfg.load(str(master))
    cpu=ref.DS41.__new__(ref.DS41);cpu.c=c;cpu.M=source;cpu.log=lambda *a:None;cpu.eh=lambda ids:None
    cpu.stats={'experts':0,'expert_bytes':0}
    class EmbeddingRows:
        def __getitem__(self,ids):return torch.from_numpy(source.rows('embed.weight',ids.numpy()).copy()).view(torch.bfloat16).float()
    cpu.w=lambda name:EmbeddingRows() if name=='embed.weight' else source.f32(name)
    actual_moe=cpu.moe
    class Captured(Exception):pass
    captured=[]
    def capture(x,layer):assert layer==0;captured.append(x);raise Captured()
    cpu.moe=capture
    report={'component':'Original complete streamed MoE on identical CPU whole-forward FFN input, not whole layer',
      'module_sha256':hashlib.sha256((modules/'faie_moe.py').read_bytes()).hexdigest(),
      'gate_sha256':hashlib.sha256(gate.read_bytes()).hexdigest(),
      'acceptance':{'relative_L2_max':.005,'cosine_min':.9999,'finite':True,'strict_expert_indices':True},
      'cases':[],'all_pass':False}
    with a.out.open('x',encoding='utf8') as output:
        try:
            with MoE(master,capacity=3,dll_directory=modules) as native:
                cancel=threading.Event();cancel.set();before=dict(native.store.stats)
                try:native.process(array('f',[0])*(3*c.dim),3,cancel)
                except InterruptedError:pass
                else:raise AssertionError('Missing cancellation')
                assert native.store.stats==before
                report['cases'].append({'name':'Cancelled MoE rejects before reads','pass':True})
                for ids in [[0,1,270],[123,456,789]]:
                    captured.clear()
                    try:cpu.forward(torch.tensor(ids))
                    except Captured:pass
                    assert len(captured)==1;x=captured[0]
                    expected=actual_moe(x,0).numpy();indices=cpu._last_route.numpy()
                    budget=native.allocated_bytes();result=native.process(array('f',x.numpy().flatten()),3)
                    observed=np.asarray(result.output).reshape(expected.shape)
                    assert np.array_equal(np.array(result.routes.indices),indices),'Selected expert IDs differ'
                    assert np.isfinite(observed).all()
                    relative=float(np.linalg.norm(observed.astype(np.float64)-expected)/max(np.linalg.norm(expected.astype(np.float64)),1e-30))
                    cosine=float(np.dot(observed.flatten().astype(np.float64),expected.flatten().astype(np.float64))/(np.linalg.norm(observed.astype(np.float64))*np.linalg.norm(expected.astype(np.float64))))
                    assert relative<=.005 and cosine>=.9999,(relative,cosine)
                    repeated=native.process(array('f',x.numpy().flatten()),3)
                    assert repeated.output.tobytes()==result.output.tobytes()
                    assert native.allocated_bytes()==budget
                    report['cases'].append({'name':'Real FFN input through complete MoE','pass':True,'ids':ids,'relative_L2':relative,'cosine':cosine,'bf16_exact_agreement':float(np.mean(observed==expected)),'max_abs_difference':float(np.max(np.abs(observed-expected))),'experts_executed':result.experts_executed,'device_buffer_bytes':budget,'repeat_exact':True,'min_selection_margin':min(result.routes.selection_margin)})
            report['all_pass']=True
        except Exception as error:report['error']=type(error).__name__+': '+str(error);raise
        finally:json.dump(report,output,indent=2);output.flush()
    print(json.dumps({'checks':len(report['cases']),'all_pass':report['all_pass'],'worst_relative_L2':max(x.get('relative_L2',0) for x in report['cases'])}))

if __name__=='__main__':main()
