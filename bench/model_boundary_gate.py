"""Catch query-boundary wiring mistakes using the actual CPU whole-forward path.

The supplied checkpoint's model source is inspected, not executed or copied into
production. A deterministic tiny fixture runs the separate FAIE CPU forward with
stand-ins for expensive attention/MoE bodies; real HC/pre/norm routing is retained.
"""
from array import array
import argparse,ast,hashlib,importlib.util,json,sys,tempfile,types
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
    import ds41_ref as ref
    rng=np.random.default_rng(316227)
    source=(a.master/'inference/model.py').read_bytes();tree=ast.parse(source.decode('utf8'))
    block=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Block')
    forward=next(n for n in block.body if isinstance(n,ast.FunctionDef) and n.name=='forward')
    collapses=sorted([n for n in ast.walk(forward) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='hc_pre'],key=lambda n:n.lineno)
    assert [n.args[1].id for n in collapses]==['pre_mix','attn_pre']
    report={'component':'Whole-forward query-boundary wiring gate',
      'module_sha256':hashlib.sha256(a.module.read_bytes()).hexdigest(),
      'gate_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'checkpoint_reference_source_sha256':hashlib.sha256(source).hexdigest(),
      'cpu_forward_source_sha256':hashlib.sha256(Path(ref.__file__).read_bytes()).hexdigest(),
      'seed':316227,'acceptance':{'native_vs_captured_cpu_relative_L2_max':.005,
                                 'v1_missing_norm_current_pre_negative_control_min_error':.05},
      'scope':'Control-flow/model-boundary fixture, not model-task quality or speed. No supplied model implementation executed.',
      'cases':[{'name':'Checkpoint Block forwards carried pre gates, then attention pre gates to FFN','pass':True}],
      'all_pass':False}
    with a.out.open('x',encoding='utf8') as output:
        try:
            d=32;vocab=5;entries=[];weights={}
            def add(name,values,dtype='F32',raw=None):
                values=np.asarray(values,dtype=np.float32);weights[name]=torch.from_numpy(values.copy())
                if raw is None:raw=values.astype('<f4').tobytes()
                entries.append((name,dtype,list(values.shape),raw))
            embed=torch.from_numpy(rng.standard_normal((vocab,d)).astype(np.float32)).bfloat16()
            add('embed.weight',embed.float().numpy(),'BF16',embed.view(torch.uint16).numpy().astype('<u2').tobytes())
            add('norm.weight',np.ones(d,dtype=np.float32));add('head.weight',rng.standard_normal((vocab,d)).astype(np.float32))
            for layer in (0,1):
                prefix=f'layers.{layer}'
                for kind in ('hc_attn','hc_ffn'):
                    add(prefix+'.'+kind+'_fn',(rng.standard_normal((24,4*d))*.1).astype(np.float32))
                    add(prefix+'.'+kind+'_base',rng.standard_normal(24).astype(np.float32))
                    add(prefix+'.'+kind+'_scale',np.array([.4,.7,1.2],dtype=np.float32))
                add(prefix+'.attn_norm.weight',np.linspace(.5,2.5,d,dtype=np.float32))
                add(prefix+'.ffn_norm.weight',np.linspace(1.5,.6,d,dtype=np.float32))
                add(prefix+'.attn.q_norm.weight',np.linspace(.7,1.3,d,dtype=np.float32))
                raw=rng.integers(0,127,size=(d,d),dtype=np.uint8);raw[raw==127]=0
                # Both signs and finite E4M3 levels, decoded only by CPU oracle.
                raw|=(rng.integers(0,2,size=(d,d),dtype=np.uint8)<<7)
                values=torch.from_numpy(raw.copy()).view(torch.float8_e4m3fn).float().numpy()
                add(prefix+'.attn.wq_a.weight',values,'F8_E4M3',raw.tobytes())
            captures={};carry=torch.zeros(3,4);carry[:,0]=1
            cpu=ref.DS41.__new__(ref.DS41)
            cpu.c=types.SimpleNamespace(n_layers=2,hc_mult=4,norm_eps=1e-20,hc_eps=1e-6,hc_sinkhorn_iters=20,engram_layer_ids=[])
            cpu.eh=lambda ids:None;cpu.w=lambda name:weights[name];cpu.log=lambda *args:None
            actual_mix=cpu.hc_mixes
            def mixes(h,prefix):
                nonlocal carry
                layer=int(prefix.split('.')[1]);result=actual_mix(h,prefix)
                if prefix.endswith('hc_attn'):
                    captures[layer]={'h':h.clone(),'carried':carry.clone(),'current_pre':result[0].clone()}
                else:carry=result[0].clone()
                return result
            def attention(x,layer,shared):
                prefix=f'layers.{layer}'
                projected=cpu.lin8(x,prefix+'.attn.wq_a')
                normalized=ref.bf(ref.rms(projected,cpu.w(prefix+'.attn.q_norm.weight'),cpu.c.norm_eps))
                captures[layer]['attention_input']=x.clone();captures[layer]['normalized']=normalized.clone()
                return normalized
            cpu.hc_mixes=mixes;cpu.attention=attention;cpu.moe=lambda x,layer:ref.bf(x*.25)
            cpu.forward([0,1,2])
            with tempfile.TemporaryDirectory() as directory:
                root=Path(directory);header={};payload=bytearray()
                for name,dtype,shape,raw in entries:
                    begin=len(payload);payload.extend(raw);header[name]={'dtype':dtype,'shape':shape,'data_offsets':[begin,len(payload)]}
                encoded=json.dumps(header,separators=(',',':')).encode();encoded+=b' '*((-len(encoded))%8)
                import struct
                (root/'weights.safetensors').write_bytes(struct.pack('<Q',len(encoded))+encoded+payload)
                (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{name:'weights.safetensors' for name,_,_,_ in entries}}))
                (root/'config.json').write_text(json.dumps({'text_config':{'hidden_size':d,'hc_mult':4,'rms_norm_eps':1e-20,'hc_eps':1e-6,'hc_sinkhorn_iters':20}}))
                negative_errors=[]
                for layer in (0,1):
                    captured=captures[layer]
                    h=captured['h'];carried=captured['carried']
                    wrong=cpu.hc_pre(h,captured['current_pre'])
                    negative_error=float(torch.linalg.vector_norm(wrong-captured['attention_input'])/torch.linalg.vector_norm(captured['attention_input']))
                    negative_errors.append(negative_error)
                    with native.QueryStage(root,layer,capacity=3,dll_directory=a.dll_directory) as stage:
                        inputs=array('f',h.numpy().flatten())
                        result=stage.process(inputs,3,carried_pre=array('f',carried.numpy().flatten()))
                        observed=np.asarray(result.attention_input).reshape(3,d)
                        expected=captured['attention_input'].numpy()
                        error=float(np.linalg.norm(observed-expected)/np.linalg.norm(expected))
                        final=np.asarray(result.normalized).reshape(3,d);gold=captured['normalized'].numpy()
                        final_error=float(np.linalg.norm(final-gold)/np.linalg.norm(gold))
                        assert error<=.005 and final_error<=.005
                        report['cases'].append({'name':'Actual CPU whole-forward boundary layer '+str(layer),'pass':True,
                            'attention_input_relative_L2':error,'normalized_query_relative_L2':final_error,
                            'v1_negative_control_relative_L2':negative_error})
                        if layer:
                            try:stage.process(inputs,3)
                            except ValueError:report['cases'].append({'name':'Noninitial layer requires explicit carried pre gates','pass':True})
                            else:raise AssertionError('Noninitial missing gate state silently accepted')
                assert max(negative_errors)>.05
                report['cases'].append({'name':'Gate rejects prior wrong-boundary negative control','pass':True,'max_relative_L2':max(negative_errors)})
            report['all_pass']=True
        except Exception as error:
            report['error']=type(error).__name__+': '+str(error);raise
        finally:json.dump(report,output,indent=2,allow_nan=False);output.flush()
    print(json.dumps({'checks':len(report['cases']),'all_pass':report['all_pass']}))

if __name__=='__main__':main()
