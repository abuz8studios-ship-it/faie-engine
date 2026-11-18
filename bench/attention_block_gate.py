"""Independent actual CPU whole-forward first-attention boundary comparison."""
import argparse,hashlib,importlib.util,json,sys,threading
from pathlib import Path
import numpy as np
import torch

class CapturedBlock(Exception):
    def __init__(self,h,branch):self.h=h;self.branch=branch

def main():
    p=argparse.ArgumentParser();p.add_argument('--module',type=Path,required=True)
    p.add_argument('--dll-directory',type=Path,required=True);p.add_argument('--master',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    sys.path.insert(0,str(a.module.resolve().parent))
    spec=importlib.util.spec_from_file_location('faie_attention_block',a.module)
    native=importlib.util.module_from_spec(spec);sys.modules[spec.name]=native;spec.loader.exec_module(native)
    sys.path.insert(0,r'E:\ABU\FAIE2\engine\ds41')
    import ds41_ref as ref
    from ds41_config import Cfg
    from st import Master
    c=Cfg.load(str(a.master));oracle=Master(str(a.master));assert 0 not in c.engram_layer_ids and c.compress_ratios[0]==0
    cpu=ref.DS41.__new__(ref.DS41);cpu.c=c;cpu.log=lambda *args:None;cpu.eh=lambda ids:None
    class EmbeddingRows:
        def __getitem__(self,ids):return torch.from_numpy(oracle.rows('embed.weight',ids.numpy()).copy()).view(torch.bfloat16).float()
    cpu.w=lambda name:EmbeddingRows() if name=='embed.weight' else oracle.f32(name)
    actual_post=cpu.hc_post
    def capture_first_post(branch,residual,post,comb):raise CapturedBlock(actual_post(branch,residual,post,comb).numpy(),branch.numpy())
    cpu.hc_post=capture_first_post
    report={'component':'Original complete first attention sub-block through residual; FFN/model generation absent',
      'module_sha256':hashlib.sha256(a.module.read_bytes()).hexdigest(),
      'gate_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'oracle_source_sha256':hashlib.sha256(Path(ref.__file__).read_bytes()).hexdigest(),
      'acceptance':{'relative_L2_max':.005,'cosine_min':.9999,'finite':True},
      'note':'Independent CPU whole-forward uses its full attention implementation then stops at first HC residual. No native intermediates substituted into expectations. Whole-model task quality/speed not measured.',
      'cases':[],'all_pass':False}
    def compare(observed,expected):
        observed=np.asarray(observed,dtype=np.float32).reshape(expected.shape)
        assert np.all(np.isfinite(observed))
        x=observed.astype(np.float64).flatten();y=expected.astype(np.float64).flatten()
        relative=float(np.linalg.norm(x-y)/np.linalg.norm(y));cosine=float(np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)))
        assert relative<=.005 and cosine>=.9999
        return {'relative_L2':relative,'cosine':cosine,'cpu_bf16_exact_agreement':float(np.mean(observed.view(np.uint32)==expected.view(np.uint32))),
                'max_abs_difference':float(np.max(np.abs(observed-expected)))}
    with a.out.open('x',encoding='utf8') as output:
        try:
            matrix=oracle.f32('layers.0.attn.wo_a.weight')
            assert torch.equal(matrix,matrix.bfloat16().float())
            del matrix
            report['cases'].append({'name':'Whole actual grouped matrix BF16 weight cast is an exact no-op','pass':True})
            with native.AttentionBlock(a.master,capacity=3,dll_directory=a.dll_directory) as model:
                initial=model.allocated_bytes();cancel=threading.Event();cancel.set();before=model.latent.store.stats['payload_bytes']
                try:model.from_token_ids([0,1,270],cancel)
                except InterruptedError:pass
                else:raise AssertionError('Cancelled block accepted')
                assert model.latent.store.stats['payload_bytes']==before
                report['cases'].append({'name':'Cancelled block rejects before embedding reads','pass':True})
                for ids in ([0,1,270],[123,456,789]):
                    try:cpu.forward(ids)
                    except CapturedBlock as state:expected_h=state.h;expected_branch=state.branch
                    else:raise AssertionError('CPU oracle failed to stop at intended boundary')
                    result=model.from_token_ids(ids)
                    row={'name':'Actual token IDs to first attention residual','pass':True,'ids':ids,
                         'branch':compare(result.branch,expected_branch),'residual':compare(result.h,expected_h),
                         'device_buffer_bytes':initial}
                    again=model.from_token_ids(ids)
                    assert result.h.tobytes()==again.h.tobytes() and model.allocated_bytes()==initial
                    row['native_repeat_exact']=True;report['cases'].append(row)
            report['all_pass']=True
        except Exception as error:
            report['error']=type(error).__name__+': '+str(error);raise
        finally:json.dump(report,output,indent=2,allow_nan=False);output.flush()
    print(json.dumps({'checks':len(report['cases']),'all_pass':report['all_pass'],
                     'worst_residual_relative_L2':max(c.get('residual',{}).get('relative_L2',0) for c in report['cases'])}))

if __name__=='__main__':main()
