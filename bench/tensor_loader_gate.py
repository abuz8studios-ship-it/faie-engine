"""Read-only independent real-checkpoint controls for the FAIE row-loader path."""
import argparse,hashlib,importlib.util,json,os,sys,time
from pathlib import Path
import numpy as np
import torch

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--master',type=Path,required=True);p.add_argument('--dll',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    spec=importlib.util.spec_from_file_location('faie_tensor_store',a.source)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    sys.path.insert(0,r'E:\ABU\FAIE2\engine\ds41')
    from st import Master
    # Existing independent reader supplies byte ranges; Torch CPU supplies dtype
    # conversions. Neither reads through the new loader or FAIE numeric kernel.
    oracle=Master(str(a.master))
    decoder=module.CudaDecoder(a.dll,device=1)
    loader=module.TensorStore(a.master)
    bf16=next(name for name,entry in oracle.t.items() if entry[1]=='BF16' and len(entry[2])==2 and entry[2][0]>=2)
    fp32=next(name for name,entry in oracle.t.items() if entry[1]=='F32' and len(entry[2])==2 and entry[2][0]>=2)
    cases=[(bf16,[1,0,1],None),(fp32,[1,0,1],None),
           ('layers.2.attn.wq_a.weight',[34,0,31,32,34],None),
           ('layers.1.engram.embed.weight',[7,0,7],None),
           ('layers.10.ffn.experts.7.w1.weight',[2,0,1,2],'fp4-e2m1')]
    report={'source_sha256':hashlib.sha256(a.source.read_bytes()).hexdigest(),
            'dll_sha256':hashlib.sha256(a.dll.read_bytes()).hexdigest(),
            'master':str(a.master),'index_sha256':hashlib.sha256((a.master/'model.safetensors.index.json').read_bytes()).hexdigest(),
            'limits':loader.limits.__dict__,'indexed_shards':len(set(loader.mapping.values())),
            'headers_opened_on_construction':loader.stats['headers_opened'],'cases':[],
            'note':'Sparse read/decode correctness and bounded buffer gates only. Not full-model inference or a performance comparison.'}
    # Fixed mathematical E2M1 levels for the independent evaluator, not inference.
    fp4=np.array([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6],dtype=np.float32)
    with a.out.open('x',encoding='utf8') as f:
        json.dump(report,f,indent=2);f.flush()
        try:
            for name,ids,quant in cases:
                data=oracle.rows(name,np.array(ids)).copy();dtype=oracle.dtype(name)
                raw=np.ascontiguousarray(data).view(np.uint8).tobytes()
                selected=loader.read_rows(name,ids)
                if raw!=selected.raw:raise AssertionError('Independent row bytes disagree')
                if dtype=='BF16':expected=torch.from_numpy(data).view(torch.bfloat16).float().numpy()
                elif dtype=='F32':expected=data.astype(np.float32)
                elif dtype=='F8_E4M3':expected=torch.from_numpy(data).view(torch.float8_e4m3fn).float().numpy()
                elif quant=='fp4-e2m1':
                    u=data.view(np.uint8);expected=np.stack((fp4[u&15],fp4[u>>4]),-1).reshape(len(ids),-1)
                else:raise AssertionError('Missing external oracle')
                scale_name=name[:-len('weight')]+'scale' if name.endswith('weight') else None
                if dtype=='F8_E4M3' or quant:
                    full_shape=oracle.shape(name);scale_shape=oracle.shape(scale_name)
                    scale_ids=np.array(ids)//32 if dtype=='F8_E4M3' and scale_shape[0]!=full_shape[0] else np.array(ids)
                    sc=oracle.rows(scale_name,scale_ids).copy()
                    values=torch.from_numpy(sc).view(torch.float8_e8m0fnu).float().numpy()
                    expected=expected*np.repeat(values,32,axis=1)[:,:expected.shape[1]]
                decoded=loader.decode_rows(name,ids,decoder,quantization=quant)
                result=np.asarray(decoded.values,dtype=np.float32).reshape(decoded.shape)
                finite=~np.isnan(expected)
                exact=bool(np.array_equal(np.isnan(result),np.isnan(expected)) and
                           np.array_equal(result.view(np.uint32)[finite],expected.view(np.uint32)[finite]))
                report['cases'].append({'tensor':name,'dtype':dtype,'rows':ids,'shape':decoded.shape,
                    'quantization':quant,'exact':exact,'input_bytes':len(raw),'output_bytes':result.nbytes,
                    'header_cache_entries':len(loader.cache)})
                if not exact:raise AssertionError('Decoded values disagree')
                f.seek(0);f.truncate();json.dump(report,f,indent=2);f.flush()
            # Explicit bounds: reject before any tensor payload is read.
            limited=module.TensorStore(a.master,module.Limits(output_bytes=16))
            try:limited.decode_rows(bf16,[0],decoder)
            except ValueError:pass
            else:raise AssertionError('Output budget was ignored')
            assert limited.stats['payload_bytes']==0
            report['output_budget_rejected_before_payload']=True
            report['stats']=dict(loader.stats);report['all_pass']=True
        except Exception as e:
            report['all_pass']=False;report['error']=type(e).__name__+': '+str(e)
            raise
        finally:
            f.seek(0);f.truncate();json.dump(report,f,indent=2);f.flush()
    print(json.dumps({'cases':len(report['cases']),'all_pass':report['all_pass'],
                      'indexed_shards':report['indexed_shards'],'stats':report['stats']}))

if __name__=='__main__':main()
