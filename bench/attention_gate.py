"""Independent CPU, analytic and masking controls for original FAIE attention math."""
from array import array
import argparse,ctypes,hashlib,importlib.util,json,math,sys
from pathlib import Path
import numpy as np
import torch

def main():
    p=argparse.ArgumentParser();p.add_argument('--module',type=Path,required=True);p.add_argument('--dll',type=Path,required=True)
    p.add_argument('--master',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    spec=importlib.util.spec_from_file_location('faie_attention',a.module);native=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=native;spec.loader.exec_module(native)
    rng=np.random.default_rng(244949)
    report={'component':'Original FAIE RoPE and bounded shared-latent window attention primitives',
      'module_sha256':hashlib.sha256(a.module.read_bytes()).hexdigest(),
      'source_sha256':hashlib.sha256(a.module.with_suffix('.cu').read_bytes()).hexdigest(),
      'dll_sha256':hashlib.sha256(a.dll.read_bytes()).hexdigest(),
      'gate_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'seed':244949,'acceptance':'Unrounded RoPE error<=2e-6+5e-6*abs(CPU); rounded RoPE within BF16 rounding of that interval; unrotated prefix bytes unchanged. Attention error<=2e-5+3e-5*abs(CPU), plus analytic and strict causal/window invariance controls.',
      'cases':[],'all_pass':False,'full_attention_block_or_model_generation':False}
    def record(name,**fields):report['cases'].append({'name':name,'pass':True,**fields})
    def f32(values):return array('f',np.asarray(values,dtype=np.float32).flatten())
    def bf(values):return torch.as_tensor(values,dtype=torch.float32).bfloat16().float().numpy()
    def reject(name,kind,fn):
        try:fn()
        except kind:record(name)
        else:raise AssertionError('Expected rejection '+name)
    def freqs(rotary,base,original,factor,fast,slow):
        f=1./(base**(torch.arange(0,rotary,2,dtype=torch.float64)/rotary))
        if original:
            def correction(rot):return rotary*math.log(original/(rot*2*math.pi))/(2*math.log(base))
            lo=max(math.floor(correction(fast)),0);hi=min(math.ceil(correction(slow)),rotary-1)
            ramp=((torch.arange(rotary//2,dtype=torch.float64)-lo)/max(hi-lo,1e-3)).clamp(0,1)
            smooth=1-ramp;f=f/factor*(1-smooth)+f*smooth
        return f
    def rotate_cpu(values,positions,frequency,rotary,inverse):
        result=torch.from_numpy(values.copy());tail=result[...,-rotary:]
        angles=torch.outer(torch.tensor(positions,dtype=torch.float64),frequency).float()
        phase=torch.polar(torch.ones_like(angles),angles)
        if inverse:phase=phase.conj()
        complex_values=torch.view_as_complex(tail.reshape(*tail.shape[:-1],-1,2).contiguous())
        rotated=torch.view_as_real(complex_values*phase[:,None,:]).flatten(-2)
        return torch.cat([result[...,:-rotary],rotated],-1).numpy()
    def attention_cpu(q,kv,sink,window):
        t,h,d=q.shape;queries=torch.from_numpy(q);keys=torch.from_numpy(kv)
        scores=torch.einsum('shd,td->sht',queries,keys)*(d**-.5)
        allowed=(torch.arange(t)[None,:]<=torch.arange(t)[:,None])&(torch.arange(t)[None,:]>torch.arange(t)[:,None]-window)
        scores=scores.masked_fill(~allowed[:,None,:],float('-inf'))
        peak=scores.amax(-1,keepdim=True).clamp_min(-1e30);numerator=torch.exp(scores-peak)
        denominator=numerator.sum(-1,keepdim=True)+torch.exp(torch.from_numpy(sink)[None,:,None]-peak)
        return torch.einsum('sht,td->shd',numerator/denominator,keys).numpy()
    with a.out.open('x',encoding='utf8') as output:
        try:
            for dims in [(0,2,64),(8,0,64),(8,2,63),(256,128,1024)]:
                reject('Workspace capacity '+str(dims),ValueError,lambda dims=dims:native.AttentionOps(*dims,dll=a.dll))
            for dimension,rotary,heads,positions,settings in [
                (18,6,3,[0,1,31,128,4096,65535,1048575],(10000.,0,1.,32.,1.)),
                (512,64,64,[0,1,1048575],(10000.,65536,16.,32.,1.)),
                (512,64,1,[0,129,65535],(10000.,0,1.,32.,1.)),
            ]:
                t=len(positions);values=rng.standard_normal((t,heads,dimension)).astype(np.float32)
                base,original,factor,fast,slow=settings;frequency=freqs(rotary,*settings)
                with native.AttentionOps(t,heads,dimension,dll=a.dll) as op:
                    op.configure_rope(rotary,*settings)
                    for inverse in (False,True):
                        expected=rotate_cpu(values,positions,frequency,rotary,inverse)
                        result=np.asarray(op.rotate(f32(values),array('q',positions),inverse=inverse,rounded=False)).reshape(values.shape)
                        bound=2e-6+5e-6*np.abs(expected)
                        assert np.all(np.abs(result-expected)<=bound)
                        assert result[...,:-rotary].tobytes()==values[...,:-rotary].tobytes()
                        record(f'RoPE D{dimension} H{heads} inverse{inverse}',max_abs_error=float(np.max(np.abs(result-expected))))
                        rounded=np.asarray(op.rotate(f32(values),array('q',positions),inverse=inverse,rounded=True)).reshape(values.shape)
                        lower=bf((expected[...,-rotary:]-bound[...,-rotary:]).astype(np.float32));upper=bf((expected[...,-rotary:]+bound[...,-rotary:]).astype(np.float32))
                        assert np.all((rounded[...,-rotary:]>=lower)&(rounded[...,-rotary:]<=upper))
                        assert rounded[...,:-rotary].tobytes()==values[...,:-rotary].tobytes()
                        record(f'Rounded RoPE D{dimension} H{heads} inverse{inverse}',cpu_bf16_tail_exact_agreement=float(np.mean(rounded[...,-rotary:]==bf(expected[...,-rotary:]))))
                    before=op.allocated_bytes()
                    assert op.rotate(f32(values),array('q',positions)).tobytes()==op.rotate(f32(values),array('q',positions)).tobytes()
                    assert op.allocated_bytes()==before;record(f'RoPE fixed buffers/repeat D{dimension} H{heads}',bytes=before)
            for t,h,d,window in [(1,1,2,1),(9,3,18,4),(129,4,64,128),(3,64,512,128)]:
                q=bf(rng.standard_normal((t,h,d)).astype(np.float32)*.5);kv=bf(rng.standard_normal((t,d)).astype(np.float32))
                sink=rng.standard_normal(h).astype(np.float32)
                with native.AttentionOps(t,h,d,dll=a.dll) as op:
                    op.upload_sink(f32(sink));observed=np.asarray(op.attend(f32(q),f32(kv),t,window)).reshape(q.shape)
                    expected=attention_cpu(q,kv,sink,window);error=np.abs(observed-expected)
                    assert np.all(error<=2e-5+3e-5*np.abs(expected))
                    record(f'Causal/window attention T{t} H{h} D{d}',max_abs_error=float(error.max()),bytes=op.allocated_bytes())
                    assert op.attend(f32(q),f32(kv),t,window).tobytes()==observed.tobytes()
                    record(f'Attention deterministic repeat T{t} H{h}')
                    if t==129:
                        altered=kv.copy();altered[0]+=10000
                        last=np.asarray(op.attend(f32(q),f32(altered),t,window)).reshape(q.shape)
                        assert last[-1].tobytes()==observed[-1].tobytes();record('Old key outside window cannot affect final query')
                        altered=kv.copy();altered[3]+=10000
                        future=np.asarray(op.attend(f32(q),f32(altered),t,window)).reshape(q.shape)
                        assert future[:3].tobytes()==observed[:3].tobytes();record('Future key cannot affect earlier queries')
            for magnitude in (0.,1e-12,1.,1e12):
                values=(rng.standard_normal((3,512))*magnitude).astype(np.float32)
                block=torch.from_numpy(values).reshape(3,-1,32)
                scale=torch.exp2(torch.ceil(torch.log2(block.abs().amax(-1,keepdim=True).clamp_min(1e-4)/448)))
                expected=((block/scale).clamp(-448,448).to(torch.float8_e4m3fn).float()*scale).reshape(3,512).bfloat16().float().numpy()
                with native.AttentionOps(3,1,512,dll=a.dll) as op:
                    observed=np.asarray(op.quantize_kv(f32(values),3)).reshape(values.shape)
                    assert np.array_equal(observed.view(np.uint32),expected.view(np.uint32));record('Fused KV activation/BF16 magnitude '+str(magnitude))
                    op.configure_rope(64,10000.)
                    rounded=np.asarray(op.rotate(f32(values),array('q',[0,1,2]),round_all=True)).reshape(3,1,512)
                    expected_rope=rotate_cpu(values[:,None,:],[0,1,2],freqs(64,10000.,0,1.,32.,1.),64,False)
                    delta=2e-6+5e-6*np.abs(expected_rope)
                    assert np.all((rounded[...,-64:]>=bf((expected_rope-delta)[...,-64:]))&(rounded[...,-64:]<=bf((expected_rope+delta)[...,-64:])))
                    # Non-rotated prefix is now explicitly rounded in this mode.
                    assert rounded[...,:-64].tobytes()==bf(values[:,None,:-64]).tobytes()
                    record('Full BF16 prefix rounding with inverse-capable RoPE magnitude '+str(magnitude))
            t,h,d=129,4,64
            with native.AttentionOps(t,h,d,dll=a.dll) as op:
                q=np.zeros((t,h,d),dtype=np.float32);kv=np.ones((t,d),dtype=np.float32);op.upload_sink(array('f',[0])*h)
                result=np.asarray(op.attend(f32(q),f32(kv),t,128)).reshape(q.shape)
                length=np.minimum(np.arange(t)+1,128).astype(np.float32)
                expected=(length/(length+1))[:,None,None]*np.ones_like(result)
                assert np.max(np.abs(result-expected))<3e-6;record('Analytic uniform logits with sink mass')
            with native.AttentionOps(3,4,64,dll=a.dll) as op:
                q=np.zeros((3,4,64),dtype=np.float32);kv=np.ones((3,64),dtype=np.float32);sink=np.array([0,80,1000,-1000],dtype=np.float32)
                op.upload_sink(f32(sink));result=np.asarray(op.attend(f32(q),f32(kv),3,128)).reshape(q.shape)
                expected=attention_cpu(q,kv,sink,128)
                assert np.all(np.abs(result-expected)<=2e-5+3e-5*np.abs(expected));record('Strong sink/overflow behavior agrees with CPU')
                reject('RoPE before configure',RuntimeError,lambda:op.rotate(f32(q),array('q',[0,1,2])))
                reject('Bad rotary width',ValueError,lambda:op.configure_rope(65,10000.))
                op.configure_rope(64,10000.)
                reject('Negative position',ValueError,lambda:op.rotate(f32(q),array('q',[-1,1,2])))
                reject('Invalid window',ValueError,lambda:op.attend(f32(q),f32(kv),3,0))
                reject('Bad KV length',ValueError,lambda:op.attend(f32(q),array('f',[0]),3,128))
                pointer=ctypes.c_void_p(123)
                assert op.create(1,257,4,64,ctypes.byref(pointer))==-2 and not pointer.value
                assert op.create(1,256,128,1024,ctypes.byref(pointer))==-3 and not pointer.value
                record('Native dimension/byte admission clears handle')
            reject('Closed attention workspace',RuntimeError,lambda:op.allocated_bytes())
            # Actual checkpoint shape/sinks, synthetic finite numerical input.
            sys.path.insert(0,r'E:\ABU\FAIE2\engine\ds41')
            from st import Master
            from ds41_config import Cfg
            c=Cfg.load(str(a.master));oracle=Master(str(a.master))
            sink=oracle.f32('layers.0.attn.attn_sink').numpy();q=bf(rng.standard_normal((3,c.n_heads,c.head_dim)).astype(np.float32));kv=bf(rng.standard_normal((3,c.head_dim)).astype(np.float32))
            with native.AttentionOps(3,c.n_heads,c.head_dim,dll=a.dll) as op:
                op.upload_sink(f32(sink));result=np.asarray(op.attend(f32(q),f32(kv),3,c.window_size)).reshape(q.shape)
                expected=attention_cpu(q,kv,sink,c.window_size);error=np.abs(result-expected)
                assert np.all(error<=2e-5+3e-5*np.abs(expected));record('Actual model attention sink/shape control',max_abs_error=float(error.max()))
            report['all_pass']=True
        except Exception as error:
            report['error']=type(error).__name__+': '+str(error);raise
        finally:json.dump(report,output,indent=2,allow_nan=False);output.flush()
    print(json.dumps({'checks':len(report['cases']),'all_pass':report['all_pass'],
        'max_recorded_error':max(c.get('max_abs_error',0) for c in report['cases'])}))

if __name__=='__main__':main()
