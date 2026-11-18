"""Independent end-to-end arithmetic controls for FAIE's partial query stage."""
from array import array
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
import numpy as np
import torch

def main():
    p=argparse.ArgumentParser();p.add_argument('--module',type=Path,required=True)
    p.add_argument('--dll-directory',type=Path,required=True);p.add_argument('--master',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    sys.path.insert(0,str(a.module.resolve().parent))
    spec=importlib.util.spec_from_file_location('faie_query_stage',a.module)
    native=importlib.util.module_from_spec(spec);sys.modules[spec.name]=native;spec.loader.exec_module(native)
    sys.path.insert(0,r'E:\ABU\FAIE2\engine\ds41')
    import ds41_ref as reference
    from ds41_config import Cfg
    from st import Master
    # Use the existing independent CPU reference without its unrelated Engram
    # initialization. All invoked reference operations use this independent reader.
    cpu=reference.DS41.__new__(reference.DS41);cpu.c=Cfg.load(str(a.master));cpu.M=Master(str(a.master))
    cpu.cache_dense=False;cpu._w={}
    rng=np.random.default_rng(173205)
    report={'component':'Original partial native query-input stage, not full attention/model generation',
            'module_sha256':hashlib.sha256(a.module.read_bytes()).hexdigest(),
            'gate_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'dll_hashes':{name:hashlib.sha256((a.dll_directory/name).read_bytes()).hexdigest() for name in ['faie_projection.dll','faie_core_ops.dll']},
            'acceptance':{'all_outputs_finite':True,'relative_L2_max':0.005,'cosine_min':0.9999,
                          'deterministic_repeated_native_bytes':True},
            'note':'CPU expectations start from original H and run independently through HC/pre, activation quantized Wq_a, BF16 and RMS. No substitution of native intermediates into expected results. Approximate gate due different valid F32 reductions; no task-quality or speed claim.',
            'cases':[],'all_pass':False}
    def compare(observed,expected):
        observed=np.asarray(observed,dtype=np.float32).reshape(expected.shape)
        assert np.all(np.isfinite(observed))
        x=observed.astype(np.float64).reshape(-1);y=expected.astype(np.float64).reshape(-1)
        if np.linalg.norm(y)==0:relative=0.0 if np.linalg.norm(x)==0 else float('inf');cosine=1.0 if relative==0 else 0.0
        else:
            relative=float(np.linalg.norm(x-y)/np.linalg.norm(y));cosine=float(np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)))
        assert relative<=0.005 and cosine>=0.9999
        return {'relative_L2':relative,'cosine':cosine,'max_abs_difference':float(np.max(np.abs(observed-expected))),
                'cpu_bf16_exact_agreement':float(np.mean(observed.view(np.uint32)==expected.view(np.uint32)))}
    with a.out.open('x',encoding='utf8') as output:
        try:
            for layer in (0,2):
                with native.QueryStage(a.master,layer=layer,capacity=3,dll_directory=a.dll_directory) as stage:
                    initial_bytes=stage.allocated_bytes()
                    for variant in ('random','zero'):
                        h=rng.standard_normal((3,4,cpu.c.dim)).astype(np.float32) if variant=='random' else np.zeros((3,4,cpu.c.dim),dtype=np.float32)
                        h=torch.from_numpy(h).bfloat16().float()
                        prefix=f'layers.{layer}'
                        carried=torch.zeros(3,4);carried[:,0]=1
                        if layer:carried=torch.from_numpy(rng.random((3,4)).astype(np.float32))
                        pooled=cpu.hc_pre(h,carried)
                        attention_input=reference.bf(reference.rms(pooled,cpu.w(prefix+'.attn_norm.weight'),cpu.c.norm_eps))
                        projected=cpu.lin8(attention_input,prefix+'.attn.wq_a')
                        normalized=reference.bf(reference.rms(projected,cpu.w(prefix+'.attn.q_norm.weight'),cpu.c.norm_eps))
                        inputs=array('f',h.numpy().flatten())
                        result=stage.process(inputs,3,carried_pre=array('f',carried.numpy().flatten()))
                        row={'layer':layer,'variant':variant,'tokens':3,'device_buffer_bytes':initial_bytes,
                             'pooled':compare(result.pooled,pooled.numpy()),
                             'attention_input':compare(result.attention_input,attention_input.numpy()),
                             'projection':compare(result.projected,projected.numpy()),
                             'normalized_query':compare(result.normalized,normalized.numpy())}
                        again=stage.process(inputs,3,carried_pre=array('f',carried.numpy().flatten()))
                        assert again.normalized.tobytes()==result.normalized.tobytes()
                        assert stage.allocated_bytes()==initial_bytes
                        row['native_repeat_exact']=True
                        try:stage.apply_residual(result,array('f',[0])*(3*cpu.c.dim),inputs)
                        except RuntimeError:row['stale_stage_result_rejected']=True
                        else:raise AssertionError('Stale query-stage state accepted')
                        report['cases'].append(row)
            report['all_pass']=True
        except Exception as error:
            report['error']=type(error).__name__+': '+str(error);raise
        finally:json.dump(report,output,indent=2,allow_nan=False);output.flush()
    print(json.dumps({'cases':len(report['cases']),'all_pass':report['all_pass'],
        'worst_normalized_relative_L2':max(r['normalized_query']['relative_L2'] for r in report['cases']),
        'lowest_normalized_cosine':min(r['normalized_query']['cosine'] for r in report['cases'])}))

if __name__=='__main__':main()
