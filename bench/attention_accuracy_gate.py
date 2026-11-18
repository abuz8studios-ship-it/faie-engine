"""Paired original-versus-FMA attention, using identical inputs and F64 oracle."""
from array import array
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--baseline-dll',type=Path,required=True);p.add_argument('--candidate-dll',type=Path,required=True);a=p.parse_args()
    work=Path(__file__).resolve().parent
    if not (work/'faie_attention.py').exists():work=work.parent/'engine/ds41'
    sys.path.insert(0,str(work))
    from faie_attention import AttentionOps
    from faie_attention_latent import AttentionLatent
    root=Path(r'G:\Models\DeepSeek-V4.1-Flash-1017');before=a.baseline_dll;after=a.candidate_dll
    rng=np.random.default_rng(62381);cases=[];samples=[]
    class Captured(Exception):pass
    fixtures=[[0,1,270],[123,456,789],[0,0,0],[482,57,9102],[0,13,13],[1,0,1],[129,270,271],[1001,42,777]]
    with AttentionLatent(root,capacity=3,dll_directory=work) as latent:
        sinks=latent.math
        import struct
        sinkname='layers.0.attn.attn_sink';sink=np.array([v[0] for v in struct.iter_unpack('<f',latent.store.read_rows(sinkname,range(64)).raw)],dtype=np.float32)
        def capture(q,k,tokens,window):
            samples.append((str(fixtures[len(samples)]),np.asarray(q).reshape(tokens,64,512).copy(),np.asarray(k).reshape(tokens,512).copy(),sink.copy(),window));raise Captured()
        latent.math.attend=capture
        for ids in fixtures:
            try:latent.from_token_ids(ids)
            except Captured:pass
    for t,h,d,window in [(3,64,512,3),(7,4,64,1),(33,3,18,17),(129,2,64,128)]:
        samples.append((str((t,h,d,window)),rng.normal(size=(t,h,d)).astype(np.float32),rng.normal(size=(t,d)).astype(np.float32),rng.normal(size=h).astype(np.float32),window))
    totals=[0.,0.];mismatches=[0,0]
    for label,q,kv,sink,window in samples:
        t,h,d=q.shape;qt=torch.from_numpy(q).double();kt=torch.from_numpy(kv).double()
        score=torch.einsum('shd,td->sht',qt,kt)*(d**-.5)
        allowed=(torch.arange(t)[None,:]<=torch.arange(t)[:,None])&(torch.arange(t)[None,:]>torch.arange(t)[:,None]-window)
        score=score.masked_fill(~allowed[:,None,:],float('-inf'));peak=score.amax(-1,keepdim=True).clamp_min(-1e30)
        exponent=(score-peak).exp();probability=exponent/(exponent.sum(-1,keepdim=True)+(torch.from_numpy(sink).double()[None,:,None]-peak).exp())
        ideal=torch.einsum('sht,td->shd',probability,kt).numpy()
        bf_ideal=torch.from_numpy(ideal.copy()).float().bfloat16().float().numpy()
        pair=[]
        for index,dll in enumerate([before,after]):
            with AttentionOps(t,h,d,dll=dll) as op:
                op.upload_sink(array('f',sink));qarray=array('f',q.flatten());karray=array('f',kv.flatten())
                result=op.attend(qarray,karray,t,window);actual=np.asarray(result).reshape(ideal.shape)
                assert op.attend(qarray,karray,t,window).tobytes()==result.tobytes()
                error=actual.astype(np.float64)-ideal;squared=float(np.sum(error**2));totals[index]+=squared
                bf_actual=torch.from_numpy(actual.copy()).bfloat16().float().numpy()
                # Only nonrotary prefix in real model samples; rotary results
                # undergo a further transform before BF16 storage.
                end=d-64 if label.startswith('[') else d
                misses=int(np.sum(bf_actual[:,:,:end]!=bf_ideal[:,:,:end]));mismatches[index]+=misses
                pair.append({'squared_error':squared,'max_abs_error':float(np.max(np.abs(error))),'bf16_disagreements_from_F64':misses,'device_bytes':op.allocated_bytes()})
                assert np.all(np.abs(error)<=2e-5+3e-5*np.abs(ideal))
        assert pair[0]['device_bytes']==pair[1]['device_bytes']
        cases.append({'name':label,'pass':True,'baseline':pair[0],'candidate':pair[1]})
    accepted=totals[1]<=totals[0]*1.02 and mismatches[1]<=mismatches[0]
    report={'all_pass':accepted,'cases':cases,'seed':62381,'baseline_dll_sha256':hashlib.sha256(before.read_bytes()).hexdigest(),'candidate_dll_sha256':hashlib.sha256(after.read_bytes()).hexdigest(),
      'candidate_source_sha256':hashlib.sha256(after.with_suffix('.cu').read_bytes()).hexdigest(),'gate_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'acceptance':'Same query/KV inputs, independent F64 oracle. Candidate aggregate squared error <=1.02*baseline; BF16 rounding disagreements cannot increase; no buffer growth. Individual fixtures need not all improve.',
      'total_squared_error':{'baseline':totals[0],'candidate':totals[1]},'total_BF16_disagreements':{'baseline':mismatches[0],'candidate':mismatches[1]},'performance_measured':False}
    with a.out.open('x',encoding='utf8') as f:json.dump(report,f,indent=2)
    print(json.dumps({'checks':len(cases),'squared_error_ratio':totals[1]/totals[0],'BF16_disagreements':[mismatches[0],mismatches[1]],'all_pass':accepted}))
    assert accepted,'Candidate failed unchanged accuracy acceptance; do not promote'
if __name__=='__main__':main()
