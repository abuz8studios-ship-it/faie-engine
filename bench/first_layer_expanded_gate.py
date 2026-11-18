"""Independent actual whole-forward first-layer integration gate."""
import argparse,hashlib,json,sys,threading
from pathlib import Path
import numpy as np
import torch

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--dll-directory',type=Path);p.add_argument('--expanded',action='store_true');a=p.parse_args()
    gate=Path(__file__).resolve();modules=gate.parent
    if not (modules/'faie_first_layer.py').exists():modules=modules.parent/'engine/ds41'
    sys.path.insert(0,str(modules))
    from faie_first_layer import FirstLayer
    sys.path.insert(0,r'E:\ABU\FAIE2\engine\ds41')
    import ds41_ref as ref
    from ds41_config import Cfg
    from st import Master
    master=Path(r'G:\Models\DeepSeek-V4.1-Flash-1017');source=Master(str(master));cfg=Cfg.load(str(master))
    cpu=ref.DS41.__new__(ref.DS41);cpu.c=cfg;cpu.M=source;cpu.log=lambda *a:None;cpu.eh=lambda ids:None
    cpu.stats={'experts':0,'expert_bytes':0}
    class EmbeddingRows:
        def __getitem__(self,ids):return torch.from_numpy(source.rows('embed.weight',ids.numpy()).copy()).view(torch.bfloat16).float()
    cpu.w=lambda name:EmbeddingRows() if name=='embed.weight' else source.f32(name)
    actual_post=cpu.hc_post;actual_read=cpu.hc_mixes;calls=[0];captured=[];pre=[]
    class Captured(Exception):pass
    def read(h,prefix):
        result=actual_read(h,prefix)
        if prefix=='layers.0.hc_ffn':pre.append(result[0].numpy())
        return result
    # Signature is checked below before any native run; do not substitute native
    # intermediates into expected values.
    cpu.hc_mixes=read
    def post(branch,h,p,c):
        result=actual_post(branch,h,p,c);calls[0]+=1
        if calls[0]==2:captured.append(result.numpy());raise Captured()
        return result
    cpu.hc_post=post
    report={'component':'Original first transformer layer from tokens through both residuals',
      'module_sha256':hashlib.sha256((modules/'faie_first_layer.py').read_bytes()).hexdigest(),
      'gate_sha256':hashlib.sha256(gate.read_bytes()).hexdigest(),
      'attention_dll_sha256':hashlib.sha256(((a.dll_directory or modules)/'faie_attention.dll').read_bytes()).hexdigest(),
      'acceptance':{'relative_L2_max':.005,'cosine_min':.9999,'strict_expert_indices':True,'carried_pre_atol':2e-4},
      'cases':[],'all_pass':False,'full_model_or_generation':False}
    with a.out.open('x',encoding='utf8') as output:
        try:
            with FirstLayer(master,3,dll_directory=a.dll_directory or modules) as native:
                event=threading.Event();event.set()
                try:native.from_token_ids([0,1,270],event)
                except InterruptedError:pass
                else:raise AssertionError('Missing cancellation')
                report['cases'].append({'name':'Precancelled first layer','pass':True})
                fixtures=[[0,1,270],[123,456,789]]
                if a.expanded:fixtures.extend([[0,0,0],[482,57,9102],[0,13,13],[1,0,1],[129,270,271],[1001,42,777]])
                for ids in fixtures:
                    calls[0]=0;captured.clear();pre.clear()
                    try:cpu.forward(torch.tensor(ids))
                    except Captured:pass
                    assert len(captured)==1 and len(pre)==1
                    expected=captured[0];indices=cpu._last_route.numpy();budget=native.allocated_bytes()
                    result=native.from_token_ids(ids);actual=np.asarray(result.h).reshape(expected.shape)
                    assert np.isfinite(actual).all()
                    relative=float(np.linalg.norm(actual.astype(np.float64)-expected)/np.linalg.norm(expected.astype(np.float64)))
                    cosine=float(np.dot(actual.flatten().astype(np.float64),expected.flatten().astype(np.float64))/(np.linalg.norm(actual.astype(np.float64))*np.linalg.norm(expected.astype(np.float64))))
                    assert relative<=.005 and cosine>=.9999,(relative,cosine)
                    assert np.array_equal(np.array(result.routes.indices),indices),'Whole-layer expert selection changed'
                    pre_error=float(np.max(np.abs(np.asarray(result.carried_pre).reshape(pre[0].shape)-pre[0])))
                    assert pre_error<=2e-4,pre_error
                    repeated=native.from_token_ids(ids);assert repeated.h.tobytes()==result.h.tobytes()
                    assert native.allocated_bytes()==budget
                    report['cases'].append({'name':'Actual tokens through complete first layer','pass':True,'ids':ids,'relative_L2':relative,'cosine':cosine,'bf16_exact_agreement':float(np.mean(actual==expected)),'max_abs_difference':float(np.max(np.abs(actual-expected))),'carried_pre_max_abs':pre_error,'device_buffer_bytes':budget,'repeat_exact':True})
            report['all_pass']=True
        except Exception as error:report['error']=type(error).__name__+': '+str(error);raise
        finally:json.dump(report,output,indent=2);output.flush()
    print(json.dumps({'checks':len(report['cases']),'all_pass':report['all_pass']}))

if __name__=='__main__':main()
