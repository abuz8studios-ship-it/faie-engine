"""Read-only independent first-layer numerical trace; no acceptance tuning."""
from array import array
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    modules=Path(__file__).resolve().parent
    if not (modules/'faie_first_layer.py').exists():modules=modules.parent/'engine/ds41'
    sys.path.insert(0,str(modules))
    from faie_first_layer import FirstLayer
    sys.path.insert(0,r'E:\ABU\FAIE2\engine\ds41')
    import ds41_ref as ref
    from st import Master
    from ds41_config import Cfg
    root=Path(r'G:\Models\DeepSeek-V4.1-Flash-1017');source=Master(str(root));cfg=Cfg.load(str(root))
    cpu=ref.DS41.__new__(ref.DS41);cpu.c=cfg;cpu.M=source;cpu.log=lambda *a:None;cpu.eh=lambda ids:None
    cpu.stats={'experts':0,'expert_bytes':0};left={};right={}
    def save(dst,name,x):dst[name]=np.asarray(x.detach().numpy() if isinstance(x,torch.Tensor) else x,dtype=np.float32).copy()
    class EmbeddingRows:
        def __getitem__(self,ids):return torch.from_numpy(source.rows('embed.weight',ids.numpy()).copy()).view(torch.bfloat16).float()
    cpu.w=lambda name:EmbeddingRows() if name=='embed.weight' else source.f32(name)
    def wrap(obj,method,hook):
        old=getattr(obj,method)
        def call(*args,**kwargs):
            result=old(*args,**kwargs);hook(args,kwargs,result);return result
        setattr(obj,method,call)
    wrap(cpu,'lin8',lambda args,kw,result:save(left,args[1],result) if args[1].startswith('layers.0.attn.') else None)
    wrap(cpu,'hc_mixes',lambda args,kw,result:[save(left,args[1]+'.'+k,v) for k,v in zip(['pre','post','comb'],result)])
    old_rms=ref.rms;rms_count=[0]
    def rms(*args):
        result=old_rms(*args);n=rms_count[0];rms_count[0]+=1
        if n<4:save(left,['attention_input','query_norm','kv_norm','ffn_input'][n],ref.bf(result))
        return result
    ref.rms=rms
    old_aq=ref.aq8
    def aq(x,*args,**kwargs):
        result=old_aq(x,*args,**kwargs)
        if tuple(x.shape)==(3,8,4096):save(left,'attention_latent',x);save(left,'group_quantized',result)
        if tuple(x.shape)==(3,512):save(left,'kv_quantized',ref.bf(result))
        return result
    ref.aq8=aq
    old_einsum=torch.einsum
    def einsum(equation,*args,**kwargs):
        result=old_einsum(equation,*args,**kwargs)
        if equation=='shd,td->sht':save(left,'attention_queries',args[0]);save(left,'attention_keys',args[1])
        if equation=='sht,td->shd':save(left,'attention_unrounded',result)
        if equation=='sgd,grd->sgr':save(left,'group_projection',ref.bf(result))
        return result
    torch.einsum=einsum
    wrap(cpu,'moe',lambda args,kw,result:save(left,'moe_output',result))
    class Captured(Exception):pass
    posts=[0];old_post=cpu.hc_post
    def post(*args):
        result=old_post(*args);posts[0]+=1
        save(left,'attention_residual' if posts[0]==1 else 'layer_output',result)
        if posts[0]==2:raise Captured()
        return result
    cpu.hc_post=post
    try:cpu.forward(torch.tensor([0,1,270]))
    except Captured:pass
    finally:ref.rms=old_rms;ref.aq8=old_aq;torch.einsum=old_einsum
    with FirstLayer(root,3,dll_directory=modules) as native:
        stage=native.attention.latent.query.stage
        wrap(stage,'process',lambda args,kw,r:[save(right,k,v) for k,v in [('attention_input',r.attention_input),('layers.0.attn.wq_a',r.projected),('query_norm',r.normalized),('layers.0.hc_attn.pre',r.hc_state.pre),('layers.0.hc_attn.post',r.hc_state.post),('layers.0.hc_attn.comb',r.hc_state.comb)]])
        wrap(native.attention.latent.query,'process',lambda args,kw,r:save(right,'layers.0.attn.wq_b',r.queries))
        wrap(native.attention.latent.kv_projection,'run',lambda args,kw,r:save(right,'layers.0.attn.wkv',r))
        wrap(native.attention.latent.kv_norm,'norm',lambda args,kw,r:save(right,'kv_norm',r))
        wrap(native.attention.latent.math,'quantize_kv',lambda args,kw,r:save(right,'kv_quantized',r))
        wrap(native.attention.latent.math,'attend',lambda args,kw,r:[save(right,'attention_queries',args[0]),save(right,'attention_keys',args[1]),save(right,'attention_unrounded',r)])
        wrap(native.attention.grouped,'run',lambda args,kw,r:[save(right,'attention_latent',args[0]),save(right,'group_projection',r)])
        wrap(native.attention,'process',lambda args,kw,r:[save(right,'attention_residual',r.h),save(right,'layers.0.attn.wo_b',r.branch)])
        wrap(native.hc,'read',lambda args,kw,r:[save(right,'layers.0.hc_ffn.'+k,v) for k,v in [('pre',r.pre),('post',r.post),('comb',r.comb)]])
        wrap(native.hc,'norm',lambda args,kw,r:save(right,'ffn_input',r))
        wrap(native.moe,'process',lambda args,kw,r:save(right,'moe_output',r.output))
        result=native.from_token_ids([0,1,270]);save(right,'layer_output',result.h)
    comparisons=[]
    for name,x in left.items():
        if name not in right:continue
        y=right[name].reshape(x.shape);error=y.astype(np.float64)-x
        mismatch=y.view(np.uint32)!=x.view(np.uint32)
        comparisons.append({'stage':name,'shape':list(x.shape),'relative_L2':float(np.linalg.norm(error)/max(np.linalg.norm(x.astype(np.float64)),1e-30)),
          'exact_fraction':float(np.mean(~mismatch)),'max_abs_difference':float(np.max(np.abs(error))),
          'per_token_relative_L2':[float(np.linalg.norm(error[t])/max(np.linalg.norm(x[t].astype(np.float64)),1e-30)) for t in range(x.shape[0])],
          'first_differences':[{'index':idx.tolist(),'cpu':float(x[tuple(idx)]),'native':float(y[tuple(idx)])} for idx in np.argwhere(mismatch)[:4]]})
    # High-precision diagnostic on the actual query/KV values of each path.
    # Evaluate dot/scaling/exp/sums in F64 on the actual F32 query/KV inputs.
    truth=[];sink=source.f32('layers.0.attn.attn_sink').double()
    for label,data in [('cpu',left),('native',right)]:
        q=torch.from_numpy(data['attention_queries'].reshape(3,64,512)).double()
        kv=torch.from_numpy(data['attention_keys'].reshape(3,512)).double()
        scores=torch.einsum('shd,td->sht',q,kv)*(512**-.5)
        mask=torch.arange(3)[None,:]<=torch.arange(3)[:,None]
        scores=scores.masked_fill(~mask[:,None,:],float('-inf'))
        maximum=scores.amax(-1,keepdim=True);exp=(scores-maximum).exp()
        probability=exp/(exp.sum(-1,keepdim=True)+(sink[None,:,None]-maximum).exp())
        expected=torch.einsum('sht,td->shd',probability,kv).numpy()
        observed=data['attention_unrounded'].reshape(3,64,512)
        # Prefix is not rotated after attention. Isolate it to avoid mixing in
        # any inverse-RoPE implementation or BF16 rounding difference.
        ideal=torch.from_numpy(expected[:,:,:448].copy()).float().bfloat16().float().numpy()
        rounded=data['attention_latent'].reshape(3,64,512)[:,:,:448]
        mismatch=rounded!=ideal
        truth.append({'path':label,'unrounded_max_abs_from_F64':float(np.max(np.abs(observed-expected))),
          'prefix_BF16_disagreements_from_F64':int(mismatch.sum()),
          'first_prefix_disagreements':[{'index':idx.tolist(),'path':float(rounded[tuple(idx)]),'F64_rounded':float(ideal[tuple(idx)]),'F64_value':float(expected[:,:,:448][tuple(idx)])} for idx in np.argwhere(mismatch)[:8]]})
    report={'fixture':[0,1,270],'diagnostic_only':True,'comparisons':comparisons,'higher_precision_attention':truth}
    with a.out.open('x',encoding='utf8') as f:json.dump(report,f,indent=2)
    print(json.dumps([{'stage':c['stage'],'relative_L2':c['relative_L2'],'exact_fraction':c['exact_fraction']} for c in comparisons],indent=2))
if __name__=='__main__':main()
