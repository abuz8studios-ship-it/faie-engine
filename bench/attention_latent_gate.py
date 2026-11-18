"""Actual token-embedding -> first attention-latent comparison, before Wo_a/Wo_b."""
import argparse,hashlib,importlib.util,json,sys,threading
from pathlib import Path
import numpy as np
import torch

class CapturedAttention(Exception):
    def __init__(self,value):self.value=value

def main():
    p=argparse.ArgumentParser();p.add_argument('--module',type=Path,required=True)
    p.add_argument('--dll-directory',type=Path,required=True);p.add_argument('--master',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    sys.path.insert(0,str(a.module.resolve().parent))
    spec=importlib.util.spec_from_file_location('faie_attention_latent',a.module)
    native=importlib.util.module_from_spec(spec);sys.modules[spec.name]=native;spec.loader.exec_module(native)
    sys.path.insert(0,r'E:\ABU\FAIE2\engine\ds41')
    import ds41_ref as ref
    from ds41_config import Cfg
    from st import Master
    c=Cfg.load(str(a.master));oracle=Master(str(a.master))
    assert 0 not in c.engram_layer_ids and c.compress_ratios[0]==0
    cpu=ref.DS41.__new__(ref.DS41);cpu.c=c;cpu.log=lambda *args:None
    # Layer0 does not use Engram; stop at its attention before later blocks.
    cpu.eh=lambda ids:None
    class EmbeddingRows:
        def __getitem__(self,ids):
            raw=oracle.rows('embed.weight',ids.numpy()).copy()
            return torch.from_numpy(raw).view(torch.bfloat16).float()
    cpu.w=lambda name:EmbeddingRows() if name=='embed.weight' else oracle.f32(name)
    def attention_before_output(x,layer,shared):
        assert layer==0
        p='layers.0.attn.';s=len(x);h=c.n_heads;d=c.head_dim;rd=c.rope_head_dim
        fc=ref.freqs(rd,s,0,c.rope_theta,c.rope_factor,c.beta_fast,c.beta_slow)
        qr=ref.bf(ref.rms(cpu.lin8(x,p+'wq_a'),cpu.w(p+'q_norm.weight'),c.norm_eps))
        q=cpu.lin8(qr,p+'wq_b').reshape(s,h,d)
        q=torch.cat([q[...,:-rd],ref.bf(ref.rope(q[...,-rd:],fc))],-1)
        kv=ref.bf(ref.rms(cpu.lin8(x,p+'wkv'),cpu.w(p+'kv_norm.weight'),c.norm_eps))
        kv=torch.cat([kv[:,:-rd],ref.bf(ref.rope(kv[:,-rd:],fc))],-1)
        kv=ref.bf(ref.aq8(kv))
        scores=torch.einsum('shd,td->sht',q,kv)*(d**-.5)
        allowed=(torch.arange(s)[None,:]<=torch.arange(s)[:,None])&(torch.arange(s)[None,:]>torch.arange(s)[:,None]-c.window_size)
        scores=scores.masked_fill(~allowed[:,None,:],float('-inf'))
        maximum=scores.amax(-1,keepdim=True).clamp_min(-1e30);numerator=torch.exp(scores-maximum)
        denominator=numerator.sum(-1,keepdim=True)+torch.exp(cpu.w(p+'attn_sink')[None,:,None]-maximum)
        latent=torch.einsum('sht,td->shd',numerator/denominator,kv)
        latent=ref.bf(torch.cat([latent[...,:-rd],ref.rope(latent[...,-rd:],fc,inverse=True)],-1))
        raise CapturedAttention(latent.numpy())
    cpu.attention=attention_before_output
    report={'component':'Original token-embedding -> first uncompressed attention latent before output projections',
      'module_sha256':hashlib.sha256(a.module.read_bytes()).hexdigest(),
      'gate_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'dll_hashes':{name:hashlib.sha256((a.dll_directory/name).read_bytes()).hexdigest() for name in ['faie_projection.dll','faie_core_ops.dll','faie_attention.dll']},
      'acceptance':{'finite':True,'relative_L2_max':.005,'cosine_min':.9999,'deterministic_native_repeats':True},
      'oracle':'Separate CPU whole-forward initialization/HC/carried-gate/norm; attention hook independently computes latent and stops before Wo_a/Wo_b. No native intermediates used as expected inputs.',
      'cases':[],'all_pass':False,'full_block_or_model_generation':False}
    with a.out.open('x',encoding='utf8') as output:
        try:
            try:native.AttentionLatent(a.master,layer=2,dll_directory=a.dll_directory)
            except NotImplementedError:report['cases'].append({'name':'Compressed attention rejected explicitly','pass':True})
            else:raise AssertionError('Unimplemented compression silently accepted')
            with native.AttentionLatent(a.master,layer=0,capacity=3,dll_directory=a.dll_directory) as model:
                cancel=threading.Event();cancel.set();before=model.store.stats['payload_bytes']
                try:model.from_token_ids([0,1,270],cancel)
                except InterruptedError:pass
                else:raise AssertionError('Cancelled work accepted')
                assert model.store.stats['payload_bytes']==before
                report['cases'].append({'name':'Pre-cancel rejects before embedding payload reads','pass':True})
                initial=model.allocated_bytes()
                for ids in ([0,1,270],[123,456,789]):
                    try:cpu.forward(ids)
                    except CapturedAttention as captured:expected=captured.value
                    else:raise AssertionError('CPU oracle did not stop at intended model boundary')
                    result=model.from_token_ids(ids)
                    observed=np.asarray(result.latent,dtype=np.float32).reshape(result.shape)
                    assert observed.shape==expected.shape and np.all(np.isfinite(observed))
                    x=observed.astype(np.float64).flatten();y=expected.astype(np.float64).flatten()
                    relative=float(np.linalg.norm(x-y)/np.linalg.norm(y));cosine=float(np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)))
                    assert relative<=.005 and cosine>=.9999
                    again=model.from_token_ids(ids)
                    assert again.latent.tobytes()==result.latent.tobytes() and model.allocated_bytes()==initial
                    report['cases'].append({'name':'Checkpoint token IDs to attention latent','pass':True,'ids':ids,
                      'shape':result.shape,'relative_L2':relative,'cosine':cosine,
                      'cpu_bf16_exact_agreement':float(np.mean(observed.view(np.uint32)==expected.view(np.uint32))),
                      'max_abs_difference':float(np.max(np.abs(observed-expected))),'device_buffer_bytes':initial,'repeat_exact':True})
            report['all_pass']=True
        except Exception as error:
            report['error']=type(error).__name__+': '+str(error);raise
        finally:json.dump(report,output,indent=2,allow_nan=False);output.flush()
    print(json.dumps({'checks':len(report['cases']),'all_pass':report['all_pass'],
                     'worst_relative_L2':max(c.get('relative_L2',0) for c in report['cases'])}))

if __name__=='__main__':main()
