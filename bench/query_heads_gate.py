"""Independent arithmetic and chunk-layout controls for original FAIE query heads."""
from array import array
import argparse,hashlib,importlib.util,json,sys,threading
from pathlib import Path
import numpy as np
import torch

def main():
    p=argparse.ArgumentParser();p.add_argument('--module',type=Path,required=True)
    p.add_argument('--dll-directory',type=Path,required=True);p.add_argument('--master',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    sys.path.insert(0,str(a.module.resolve().parent))
    spec=importlib.util.spec_from_file_location('faie_query_heads',a.module);native=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=native;spec.loader.exec_module(native)
    from faie_projection_stream import StreamedProjection
    from faie_projection import Projection
    from faie_tensor_store import TensorStore
    sys.path.insert(0,r'E:\ABU\FAIE2\engine\ds41')
    import ds41_ref as ref
    from ds41_config import Cfg
    from st import Master
    cpu=ref.DS41.__new__(ref.DS41);cpu.c=Cfg.load(str(a.master));cpu.M=Master(str(a.master));cpu.cache_dense=False;cpu._w={}
    rng=np.random.default_rng(223607)
    report={'component':'Original native query-head expansion before RoPE/attention',
            'module_sha256':hashlib.sha256(a.module.read_bytes()).hexdigest(),
            'stream_sha256':hashlib.sha256(a.module.with_name('faie_projection_stream.py').read_bytes()).hexdigest(),
            'gate_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'acceptance':{'relative_L2_max':0.005,'cosine_min':0.9999,'chunk_layout_vs_unchunked_bytes_exact':True},
            'seed':223607,'cases':[],'all_pass':False,
            'limitations':'Not full attention/model generation; repeated weight I/O, host transfers and platform overhead remain. No performance/quality gain claim.'}
    def record(name,**fields):report['cases'].append({'name':name,'pass':True,**fields})
    with a.out.open('x',encoding='utf8') as output:
        try:
            store=TensorStore(a.master);name='layers.2.attn.wq_a.weight';shape=store.info(name).shape
            inputs=array('f',rng.standard_normal((3,shape[1])).astype(np.float32).flatten())
            with StreamedProjection(store,name,3,chunk_rows=333,dll=a.dll_directory/'faie_projection.dll') as stream:
                cancel=threading.Event();cancel.set();before=store.stats['payload_bytes']
                try:stream.run(inputs,3,cancel)
                except InterruptedError:pass
                else:raise AssertionError('Pre-cancelled stream was accepted')
                assert store.stats['payload_bytes']==before;record('Pre-cancel rejects before weight payload reads')
                result=stream.run(inputs,3)
                assert stream.last_chunks==4
                with Projection(*shape,3,dll=a.dll_directory/'faie_projection.dll') as ordinary:
                    ordinary.load_rows(store,name,range(shape[0]));expected=ordinary.run(inputs,3)
                assert result.tobytes()==expected.tobytes();record('Partial final chunk preserves all vector/row output bytes',chunks=4,chunk_rows=333)
            for layer in (0,2):
                with native.QueryHeads(a.master,layer=layer,capacity=3,dll_directory=a.dll_directory) as model:
                    values=torch.from_numpy(rng.standard_normal((3,4,cpu.c.dim)).astype(np.float32)).bfloat16().float()
                    prefix=f'layers.{layer}'
                    carried=torch.zeros(3,4);carried[:,0]=1
                    if layer:carried=torch.from_numpy(rng.random((3,4)).astype(np.float32))
                    pooled=cpu.hc_pre(values,carried)
                    attention_input=ref.bf(ref.rms(pooled,cpu.w(prefix+'.attn_norm.weight'),cpu.c.norm_eps))
                    projected=cpu.lin8(attention_input,prefix+'.attn.wq_a')
                    normalized=ref.bf(ref.rms(projected,cpu.w(prefix+'.attn.q_norm.weight'),cpu.c.norm_eps))
                    expected=cpu.lin8(normalized,prefix+'.attn.wq_b').numpy().reshape(3,cpu.c.n_heads,cpu.c.head_dim)
                    result=model.process(array('f',values.numpy().flatten()),3,carried_pre=array('f',carried.numpy().flatten()))
                    assert result.shape==expected.shape
                    observed=np.asarray(result.queries).reshape(result.shape)
                    assert np.all(np.isfinite(observed))
                    x=observed.astype(np.float64).flatten();y=expected.astype(np.float64).flatten()
                    relative=float(np.linalg.norm(x-y)/np.linalg.norm(y));cosine=float(np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)))
                    assert relative<=0.005 and cosine>=0.9999
                    assert model.expansion.last_chunks==8
                    record('Complete checkpoint query-head path layer '+str(layer),shape=result.shape,
                           relative_L2=relative,cosine=cosine,cpu_bf16_exact_agreement=float(np.mean(observed.view(np.uint32)==expected.view(np.uint32))),
                           matrix_raw_bytes=32768*1280,device_buffer_bytes=model.allocated_bytes(),stream_device_buffer_bytes=model.expansion.allocated_bytes(),chunks=8)
            report['all_pass']=True
        except Exception as error:
            report['error']=type(error).__name__+': '+str(error);raise
        finally:json.dump(report,output,indent=2,allow_nan=False);output.flush()
    print(json.dumps({'checks':len(report['cases']),'all_pass':report['all_pass'],
                      'max_relative_L2':max(r.get('relative_L2',0) for r in report['cases'])}))

if __name__=='__main__':main()
