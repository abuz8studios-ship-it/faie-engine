"""Independent CPU controls for original FAIE RMSNorm and hyper-connections."""
from array import array
import argparse,ctypes,hashlib,importlib.util,json,math,sys
from pathlib import Path
import numpy as np
import torch

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m

def main():
    p=argparse.ArgumentParser();p.add_argument('--module',type=Path,required=True);p.add_argument('--dll',type=Path,required=True)
    p.add_argument('--master',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    ops=load('faie_core_ops',a.module)
    tensors=load('faie_tensor_store',Path(r'E:\ABU\FAIE2\engine\ds41\faie_tensor_store.py'))
    cfg_bytes=(a.master/'config.json').read_bytes();cfg=json.loads(cfg_bytes)['text_config']
    assert cfg['hc_mult']==4
    norm_eps=cfg['rms_norm_eps'];hc_eps=cfg['hc_eps'];iterations=cfg['hc_sinkhorn_iters']
    rng=np.random.default_rng(141421)
    report={'component':'Original FAIE RMSNorm/four-stream HC, not full model execution',
            'module_sha256':hashlib.sha256(a.module.read_bytes()).hexdigest(),
            'source_sha256':hashlib.sha256(a.module.with_suffix('.cu').read_bytes()).hexdigest(),
            'dll_sha256':hashlib.sha256(a.dll.read_bytes()).hexdigest(),
            'gate_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'config_sha256':hashlib.sha256(cfg_bytes).hexdigest(),'seed':141421,
            'model_settings':{'hc_mult':4,'norm_epsilon':norm_eps,'hc_epsilon':hc_eps,'iterations':iterations},
            'acceptance':'HC coefficients abs error <=3e-6+3e-5*abs(CPU); unrounded RMS abs error <=5e-6+3e-5*abs(CPU). BF16 pool/write bounded by independent arithmetic, measured coefficient errors and prespecified FP32 accumulation interval; exact CPU BF16 agreement reported separately.',
            'cases':[],'all_pass':False,'full_model_quality_or_speed_proven':False}
    def record(name,**fields):report['cases'].append({'name':name,'pass':True,**fields})
    def reject(name,kind,fn):
        try:fn()
        except kind:record(name)
        else:raise AssertionError('Expected rejection '+name)
    def f32(values):return array('f',np.asarray(values,dtype=np.float32).flatten())
    def bf(values):return torch.as_tensor(values,dtype=torch.float32).bfloat16().float().numpy()
    def hc_reference(h,fn,base,scale):
        t=torch.from_numpy(h);flat=t.flatten(1)
        mix=(flat@torch.from_numpy(fn).T)*torch.rsqrt(flat.square().mean(-1,keepdim=True)+norm_eps)
        b=torch.from_numpy(base);s=torch.from_numpy(scale)
        pre=torch.sigmoid(mix[:,:4]*s[0]+b[:4])+hc_eps
        post=2*torch.sigmoid(mix[:,4:8]*s[1]+b[4:8])
        matrix=(mix[:,8:]*s[2]+b[8:]).reshape(-1,4,4).softmax(-1)+hc_eps
        matrix=matrix/(matrix.sum(-2,keepdim=True)+hc_eps)
        for _ in range(iterations-1):
            matrix=matrix/(matrix.sum(-1,keepdim=True)+hc_eps)
            matrix=matrix/(matrix.sum(-2,keepdim=True)+hc_eps)
        return pre.numpy(),post.numpy(),matrix.numpy()
    def coefficient(name,observed,expected):
        error=np.abs(observed-expected);bound=3e-6+3e-5*np.abs(expected)
        assert np.all(error<=bound),name+' coefficient error'
        record(name,max_abs_error=float(error.max()))
    def rounded_interval(name,observed,ideal,bound,expected_bf16):
        lower=bf((ideal-bound).astype(np.float32));upper=bf((ideal+bound).astype(np.float32))
        assert np.all((observed>=lower)&(observed<=upper)),name+' BF16 interval'
        assert np.all((np.ascontiguousarray(observed).view(np.uint32)&65535)==0),name+' non-BF16 result'
        agreement=float(np.mean(observed.view(np.uint32)==np.ascontiguousarray(expected_bf16).view(np.uint32)))
        record(name,cpu_bf16_exact_agreement=agreement,max_abs_difference=float(np.max(np.abs(observed-expected_bf16))))
    def hc_case(name,h,fn,base,scale,store=None,prefix=None):
        tokens,_,dimension=h.shape
        reference_pre,reference_post,reference_comb=hc_reference(h,fn,base,scale)
        with ops.CoreOps(dimension,tokens,dll=a.dll) as op:
            if store is not None:op.load_hc(store,prefix)
            else:op.upload_hc(f32(np.concatenate([fn.flatten(),base,scale])))
            start=op.allocated_bytes();state=op.read(f32(h),tokens,norm_eps,hc_eps,iterations)
            pre=np.asarray(state.pre).reshape(tokens,4);post=np.asarray(state.post).reshape(tokens,4)
            comb=np.asarray(state.comb).reshape(tokens,4,4);pooled=np.asarray(state.x).reshape(tokens,dimension)
            coefficient(name+' pre',pre,reference_pre);coefficient(name+' post',post,reference_post)
            coefficient(name+' Sinkhorn',comb,reference_comb)
            u=2**-24;gamma=8*u/(1-8*u)
            ideal=np.einsum('sk,skd->sd',reference_pre.astype(np.float64),h.astype(np.float64))
            coefficient_error=np.einsum('sk,skd->sd',np.abs(pre-reference_pre).astype(np.float64),np.abs(h).astype(np.float64))
            magnitude=np.einsum('sk,skd->sd',np.abs(pre).astype(np.float64),np.abs(h).astype(np.float64))
            bound=coefficient_error+2*gamma*magnitude+np.abs(ideal)*np.finfo(np.float32).eps+1e-43
            expected=bf((torch.from_numpy(reference_pre).unsqueeze(-1)*torch.from_numpy(h)).sum(1).numpy())
            rounded_interval(name+' pooled input',pooled,ideal,bound,expected)
            branch=bf(rng.standard_normal((tokens,dimension)).astype(np.float32))
            residual=bf(rng.standard_normal((tokens,4,dimension)).astype(np.float32))
            result=np.asarray(op.post(state,f32(branch),f32(residual))).reshape(tokens,4,dimension)
            ideal=reference_post.astype(np.float64)[...,None]*branch[:,None,:].astype(np.float64)+np.einsum('skj,skd->sjd',reference_comb.astype(np.float64),residual.astype(np.float64))
            coeff_error=np.abs(post-reference_post).astype(np.float64)[...,None]*np.abs(branch[:,None,:]).astype(np.float64)+np.einsum('skj,skd->sjd',np.abs(comb-reference_comb).astype(np.float64),np.abs(residual).astype(np.float64))
            magnitude=np.abs(post).astype(np.float64)[...,None]*np.abs(branch[:,None,:]).astype(np.float64)+np.einsum('skj,skd->sjd',np.abs(comb).astype(np.float64),np.abs(residual).astype(np.float64))
            bound=coeff_error+2*gamma*magnitude+np.abs(ideal)*np.finfo(np.float32).eps+1e-43
            expected=bf((torch.from_numpy(reference_post)[...,None]*torch.from_numpy(branch)[:,None,:]+torch.einsum('skj,skd->sjd',torch.from_numpy(reference_comb),torch.from_numpy(residual))).numpy())
            rounded_interval(name+' residual output',result,ideal,bound,expected)
            carried=rng.random((tokens,4)).astype(np.float32)
            external=np.asarray(op.pool(state,f32(carried))).reshape(tokens,dimension)
            ideal=np.einsum('sk,skd->sd',carried.astype(np.float64),h.astype(np.float64))
            magnitude=np.einsum('sk,skd->sd',np.abs(carried).astype(np.float64),np.abs(h).astype(np.float64))
            bound=2*gamma*magnitude+np.abs(ideal)*np.finfo(np.float32).eps+1e-43
            expected=bf((torch.from_numpy(carried)[...,None]*torch.from_numpy(h)).sum(1).numpy())
            rounded_interval(name+' explicit carried pre pooling',external,ideal,bound,expected)
            mix_only=op.read(f32(h),tokens,norm_eps,hc_eps,iterations,pool_current=False)
            assert len(mix_only.x)==0
            assert op.pool(mix_only,f32(carried)).tobytes()==external.tobytes()
            record(name+' mix-only read skips unused pooling')
            assert op.allocated_bytes()==start;record(name+' fixed device buffer',bytes=start)
            newer=op.read(f32(h),tokens,norm_eps,hc_eps,iterations)
            reject(name+' stale read ticket',RuntimeError,lambda:op.post(state,f32(branch),f32(residual)))
            assert newer.ticket!=state.ticket
    def rms_case(name,values,weights,store=None,weight_name=None):
        tokens,dimension=values.shape
        expected=torch.from_numpy(weights)*(torch.from_numpy(values)*torch.rsqrt(torch.from_numpy(values).square().mean(-1,keepdim=True)+norm_eps))
        expected=expected.numpy()
        with ops.CoreOps(dimension,tokens,dll=a.dll) as op:
            if store is not None:op.load_norm(store,weight_name)
            else:op.upload_norm(f32(weights))
            unrounded=np.asarray(op.norm(f32(values),tokens,norm_eps,False)).reshape(values.shape)
            error=np.abs(unrounded-expected)
            assert np.all(error<=5e-6+3e-5*np.abs(expected)),name+' independent RMS error'
            record(name+' unrounded',max_abs_error=float(error.max()),bytes=op.allocated_bytes())
            rounded=np.asarray(op.norm(f32(values),tokens,norm_eps,True)).reshape(values.shape)
            cpu_round=bf(unrounded)
            assert np.array_equal(rounded.view(np.uint32),cpu_round.view(np.uint32)),name+' BF16 rounding'
            record(name+' rounded',cpu_bf16_exact_agreement=float(np.mean(rounded.view(np.uint32)==bf(expected).view(np.uint32))))
    with a.out.open('x',encoding='utf8') as output:
        try:
            for dimension,tokens,scale_input in [(1,1,1),(17,3,1),(128,8,1),(128,2,1e-12),(128,1,0)]:
                h=bf(rng.standard_normal((tokens,4,dimension)).astype(np.float32)*scale_input)
                fn=(rng.standard_normal((24,4*dimension))/math.sqrt(4*dimension)).astype(np.float32)
                base=rng.standard_normal(24).astype(np.float32);scale=np.array([1.,.5,2.],dtype=np.float32)
                hc_case(f'Synthetic HC D{dimension} T{tokens} scale{scale_input}',h,fn,base,scale)
                rms_case(f'Synthetic RMS D{dimension} T{tokens}',h[:,0,:].copy(),rng.standard_normal(dimension).astype(np.float32))
            with ops.CoreOps(17,2,dll=a.dll) as op:
                reject('HC read before upload',RuntimeError,lambda:op.read(array('f',[0])*68))
                reject('RMS before upload',RuntimeError,lambda:op.norm(array('f',[0])*17))
                reject('Bad HC parameter count',ValueError,lambda:op.upload_hc(array('f',[0])))
                reject('Bad norm weight count',ValueError,lambda:op.upload_norm(array('f',[0])))
                op.upload_hc(array('f',[0])*(96*17+27));op.upload_norm(array('f',[1])*17)
                state=op.read(array('f',[0])*68)
                reject('Invalid epsilon',ValueError,lambda:op.read(array('f',[0])*68,norm_epsilon=0))
                reject('Invalid iterations',ValueError,lambda:op.read(array('f',[0])*68,iterations=0))
                reject('Token count exceeds capacity',ValueError,lambda:op.norm(array('f',[0])*51,tokens=3))
                with ops.CoreOps(17,dll=a.dll) as other:
                    reject('Foreign HC state owner',ValueError,lambda:other.post(state,array('f',[0])*17,array('f',[0])*68))
                zero=np.asarray(op.norm(array('f',[0])*17))
                assert np.all(zero==0);record('Zero RMS finite with actual model epsilon')
                pointer=ctypes.c_void_p(123)
                assert op.create(1,9000,1,ctypes.byref(pointer))==-2 and not pointer.value
                record('Native capacity rejection clears handle')
                sample=(ctypes.c_float*17)();target=(ctypes.c_float*17)()
                assert op.norm_run_fn(op.handle,sample,16,target,17,1,norm_eps,1)==-3
                assert op.norm_run_fn(op.handle,sample,17,target,17,1,0.,1)==-5
                record('Native RMS count and epsilon admission')
            reject('Closed core workspace',RuntimeError,lambda:op.norm(array('f',[0])*17))
            reject('Unsupported stream count',ValueError,lambda:ops.CoreOps(17,streams=3,dll=a.dll))
            sys.path.insert(0,r'E:\ABU\FAIE2\engine\ds41')
            from st import Master
            oracle=Master(str(a.master));store=tensors.TensorStore(a.master)
            dimension=cfg['hidden_size']
            for prefix in ['layers.0.hc_attn','layers.0.hc_ffn']:
                fn=oracle.f32(prefix+'_fn').numpy();base=oracle.f32(prefix+'_base').numpy();scale=oracle.f32(prefix+'_scale').numpy()
                h=bf(rng.standard_normal((3,4,dimension)).astype(np.float32))
                hc_case('Checkpoint '+prefix,h,fn,base,scale,store,prefix)
            weight_name='layers.0.attn.q_norm.weight'
            weights=oracle.f32(weight_name).numpy();values=bf(rng.standard_normal((3,len(weights))).astype(np.float32))
            rms_case('Checkpoint Q RMS',values,weights,store,weight_name)
            report['all_pass']=True
        except Exception as error:
            report['error']=type(error).__name__+': '+str(error);raise
        finally:
            json.dump(report,output,indent=2,allow_nan=False);output.flush()
    print(json.dumps({'checks':len(report['cases']),'all_pass':report['all_pass'],
        'max_recorded_error':max(c.get('max_abs_error',0) for c in report['cases']),
        'max_device_buffer_bytes':max(c.get('bytes',0) for c in report['cases'])}))

if __name__=='__main__':main()
