"""Independent CPU arithmetic controls for FAIE quantized CUDA linear operations."""
from array import array
import argparse,concurrent.futures,ctypes,hashlib,importlib.util,json,math,sys
from pathlib import Path
import numpy as np
import torch

def import_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module

def main():
    p=argparse.ArgumentParser();p.add_argument('--module',type=Path,required=True)
    p.add_argument('--dll',type=Path,required=True);p.add_argument('--master',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    linear=import_file('faie_quant_linear',a.module)
    tensor=import_file('faie_tensor_store',Path(r'E:\ABU\FAIE2\engine\ds41\faie_tensor_store.py'))
    rng=np.random.default_rng(1618033)
    fp4=np.array([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6],dtype=np.float32)
    report={'component':'Original FAIE quantized linear primitive, not a model runtime',
            'module_sha256':hashlib.sha256(a.module.read_bytes()).hexdigest(),
            'dll_sha256':hashlib.sha256(a.dll.read_bytes()).hexdigest(),
            'cuda_source_sha256':hashlib.sha256(a.module.with_suffix('.cu').read_bytes()).hexdigest(),
            'seed':1618033,'cases':[],
            'acceptance':'Finite outputs agree with independent FP64 dot products within a conservative FP32 accumulation bound; NaN/Inf classification matches float32 output. No activation quantization or BF16 rounding implied.',
            'error_bound':'max(1e-6,2*gamma(n)*sum(abs(w*x))+eps32*abs(reference)); n=2*ceil(K/256)+10, u=2^-24, gamma=n*u/(1-n*u)',
            'platform_dependencies':['CUDA SDK/runtime','MSVC C++ runtime'],
            'evaluator_only_dependencies':['NumPy CPU arithmetic','Torch CPU dtype conversion','existing independent st.py reader'],
            'full_model_inference':False,'all_pass':False}
    def record(name,**fields):report['cases'].append({'name':name,'pass':True,**fields})
    def expect_error(name,kind,fn):
        try:fn()
        except kind:record(name)
        else:raise AssertionError('Expected rejection: '+name)
    def decode(raw,shape,fmt,scales=None,scale_rows=1):
        u=np.frombuffer(raw,dtype=np.uint8)
        if fmt:
            weights=np.stack((fp4[u&15],fp4[u>>4]),-1).reshape(shape)
        else:weights=torch.from_numpy(u.copy()).view(torch.float8_e4m3fn).float().numpy().reshape(shape)
        if scales is not None:
            sc=np.frombuffer(scales,dtype=np.uint8).copy().reshape((shape[0]+scale_rows-1)//scale_rows,(shape[1]+31)//32)
            values=torch.from_numpy(sc).view(torch.float8_e8m0fnu).float().numpy()
            expanded=np.repeat(np.repeat(values,scale_rows,0),32,1)[:shape[0],:shape[1]]
            weights=weights*expanded
        return weights
    def assess(name,result,weights,inputs,**fields):
        rows,columns=weights.shape
        x=np.asarray(inputs,dtype=np.float32).reshape(-1,columns)
        with np.errstate(invalid='ignore',over='ignore'):
            expected=x.astype(np.float64)@weights.astype(np.float64).T
            expected32=expected.astype(np.float32)
        observed=np.asarray(result,dtype=np.float32).reshape(x.shape[0],rows)
        assert np.array_equal(np.isnan(observed),np.isnan(expected32)),name+' NaN classification'
        assert np.array_equal(np.isposinf(observed),np.isposinf(expected32)),name+' +Inf classification'
        assert np.array_equal(np.isneginf(observed),np.isneginf(expected32)),name+' -Inf classification'
        finite=np.isfinite(expected32)
        with np.errstate(invalid='ignore'):
            magnitude=np.abs(x.astype(np.float64))@np.abs(weights.astype(np.float64)).T
        n=2*math.ceil(columns/256)+10;u=2**-24;gamma=n*u/(1-n*u)
        bound=np.maximum(1e-6,2*gamma*magnitude+np.finfo(np.float32).eps*np.abs(expected))
        errors=np.abs(observed.astype(np.float64)-expected)
        assert np.all(errors[finite]<=bound[finite]),name+' accumulation bound'
        record(name,shape=[rows,columns],vectors=x.shape[0],
               max_abs_error=float(errors[finite].max()) if np.any(finite) else 0,
               max_error_bound_fraction=float((errors[finite]/bound[finite]).max()) if np.any(finite) else 0,**fields)
        return observed
    def generated(shape,fmt):
        count=math.prod(shape)//(2 if fmt else 1)
        raw=rng.integers(0,256,size=count,dtype=np.uint8)
        if not fmt:raw[(raw&127)==127]=0
        return raw.tobytes()
    with a.out.open('x',encoding='utf8') as output:
        try:
            for dims in [(0,32,1),(2,0,1),(2,32,9),(4096,4096,1)]:
                expect_error('Python capacity rejection '+str(dims),ValueError,lambda dims=dims:linear.QuantizedLinear(*dims,dll=a.dll))
            configurations=[
                ('FP8 unscaled tail',(3,17),0,None,1,3),
                ('FP8 tile partial edges',(35,67),0,'tile',32,4),
                ('FP8 row scales',(5,96),0,'row',1,2),
                ('FP4 partial block',(7,66),1,'row',1,3),
                ('FP4 full block',(4,128),1,'row',1,8),
                ('FP8 wide cancellation',(3,8192),0,'row',1,2),
            ]
            for name,shape,fmt,scale_kind,scale_rows,vectors in configurations:
                raw=generated(shape,fmt)
                scales=None if scale_kind is None else rng.integers(124,130,size=((shape[0]+scale_rows-1)//scale_rows)*((shape[1]+31)//32),dtype=np.uint8).tobytes()
                weights=decode(raw,shape,fmt,scales,scale_rows)
                values=rng.standard_normal((vectors,shape[1])).astype(np.float32)
                if 'cancellation' in name:values[:,1::2]=-values[:,::2]
                inputs=array('f',values.flatten())
                with linear.QuantizedLinear(*shape,vectors,dll=a.dll) as workspace:
                    before=workspace.allocated_bytes()
                    expect_error(name+' run before upload',RuntimeError,lambda:workspace.run(inputs,vectors))
                    workspace.upload(raw,shape,fmt,scales,scale_rows)
                    first=workspace.run(inputs,vectors)
                    assess(name,first,weights,inputs,workspace_bytes=before)
                    for _ in range(3):
                        assert workspace.run(inputs,vectors).tobytes()==first.tobytes(),name+' nondeterministic repeated output'
                    assert workspace.allocated_bytes()==before
                    record(name+' deterministic repeats and fixed workspace',repeats=3,workspace_bytes=before)
                    zeros=array('f',[0.0])*len(inputs)
                    assess(name+' zero vector',workspace.run(zeros,vectors),weights,zeros)
                    expect_error(name+' bad input count',ValueError,lambda:workspace.run(array('f',[1]),vectors))
                    expect_error(name+' bad input dtype',TypeError,lambda:workspace.run([0.0]*len(inputs),vectors))
                    expect_error(name+' invalid upload',ValueError,lambda:workspace.upload(b'',shape,fmt))
                    expect_error(name+' failed upload disables run',RuntimeError,lambda:workspace.run(inputs,vectors))
                    workspace.upload(raw,shape,fmt,scales,scale_rows)
                expect_error(name+' closed workspace',RuntimeError,lambda:workspace.run(inputs,vectors))
            # Native admission gates, bypassing Python's validation.
            with linear.QuantizedLinear(4,64,2,dll=a.dll) as w:
                pointer=ctypes.c_void_p(123)
                assert w.create(1,70000,1,1,ctypes.byref(pointer))==-2 and not pointer.value
                record('Native create rejects dimensions and clears output handle')
                assert w.create(1,4096,4096,1,ctypes.byref(pointer))==-3 and not pointer.value
                record('Native create rejects oversized allocation')
                source=(ctypes.c_float*64)();target=(ctypes.c_float*4)()
                assert w.run_fn(w.handle,source,64,target,4,1)==-2
                record('Native run refuses absent upload')
                raw=bytes([0x38])*256
                weight_buffer=ctypes.create_string_buffer(raw,len(raw));scale_buffer=ctypes.create_string_buffer(bytes([127])*8,8)
                for label,args,code in [
                    ('native weight bytes',(weight_buffer,255,None,0,4,64,0,0,0),-4),
                    ('native scale geometry',(weight_buffer,256,scale_buffer,8,4,64,0,2,32),-5),
                    ('native scale length',(weight_buffer,256,scale_buffer,7,4,64,0,1,32),-6),
                    ('native absent scale pointer',(weight_buffer,256,None,8,4,64,0,1,32),-7),
                ]:
                    assert w.upload_fn(w.handle,*args)==code,label
                    record(label)
                w.upload(raw,(4,64),0)
                assert w.run_fn(w.handle,source,63,target,4,1)==-3
                record('Native run rejects wrong input count')
                assert w.upload_fn(w.handle,None,256,None,0,4,64,0,0,0)==-1
                assert w.run_fn(w.handle,source,64,target,4,1)==-2
                record('Native bad upload invalidates previous weights')
                w.upload(raw,(4,64),0)
                vectors=[array('f',[float(i)])*64 for i in (1,2,3,4)]
                with concurrent.futures.ThreadPoolExecutor(4) as pool:results=list(pool.map(w.run,vectors))
                for i,result in enumerate(results,1):assert list(result)==[64.*i]*4
                record('Concurrent adapter calls preserve request identity')
                with linear.QuantizedLinear(1,32,dll=a.dll) as other:
                    other.upload(bytes([0x40])*32,(1,32),0)
                    assert list(other.run(array('f',[1])*32))==[64]
                assert list(w.run(array('f',[1])*64))==[64]*4
                record('Closing another workspace does not alter this workspace')
                nan_raw=bytes([0x7f])+bytes([0x38])*255
                w.upload(nan_raw,(4,64),0)
                assess('NaN propagation',w.run(array('f',[1])*64),decode(nan_raw,(4,64),0),array('f',[1])*64)
            # Real selected rows: independent reader + CPU format arithmetic.
            sys.path.insert(0,r'E:\ABU\FAIE2\engine\ds41')
            from st import Master
            oracle=Master(str(a.master));loader=tensor.TensorStore(a.master)
            for name,ids,quant in [
                ('layers.2.attn.wq_a.weight',[34,0,31,32,34],None),
                ('layers.1.engram.embed.weight',[7,0,7],None),
                ('layers.10.ffn.experts.7.w1.weight',[2,0,1,2],'fp4-e2m1'),
                ('layers.2.attn.wq_a.weight',list(range(oracle.shape('layers.2.attn.wq_a.weight')[0])),None)]:
                fmt=1 if quant else 0
                rows=np.array(ids);raw=oracle.rows(name,rows).copy().view(np.uint8).tobytes()
                columns=oracle.shape(name)[1]*(2 if fmt else 1);shape=(len(ids),columns)
                scale_name=name[:-len('weight')]+'scale'
                scale_ids=rows//32 if fmt==0 and oracle.shape(scale_name)[0]!=oracle.shape(name)[0] else rows
                scales=oracle.rows(scale_name,scale_ids).copy().view(np.uint8).tobytes()
                expected_weights=decode(raw,shape,fmt,scales)
                inputs=array('f',rng.standard_normal((3,columns)).astype(np.float32).flatten())
                with linear.QuantizedLinear(*shape,3,dll=a.dll) as w:
                    metadata=w.load_rows(loader,name,ids,quantization=quant)
                    assert metadata['shape']==shape
                    assess('Checkpoint '+name+(' full matrix' if len(ids)>100 else ' selected rows'),w.run(inputs,3),expected_weights,inputs,
                           selected_rows=ids if len(ids)<100 else 'all rows in source order',workspace_bytes=w.allocated_bytes())
            report['loader_stats']=loader.stats;report['all_pass']=True
        except Exception as error:
            report['error']=type(error).__name__+': '+str(error)
            raise
        finally:
            json.dump(report,output,indent=2,allow_nan=False);output.flush()
    print(json.dumps({'cases':len(report['cases']),'all_pass':report['all_pass'],
                      'max_abs_error':max(c.get('max_abs_error',0) for c in report['cases']),
                      'largest_workspace_bytes':max(c.get('workspace_bytes',0) for c in report['cases'])}))

if __name__=='__main__':main()
