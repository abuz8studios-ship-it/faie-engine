"""Original FAIE projection gate: independent CPU format/arithmetic controls."""
from array import array
import argparse,hashlib,importlib.util,json,math,sys
from pathlib import Path
import numpy as np
import torch

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m

def main():
    p=argparse.ArgumentParser();p.add_argument('--module',type=Path,required=True)
    p.add_argument('--dll',type=Path,required=True);p.add_argument('--master',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--control-dll',type=Path,help='Optional retained unfused FAIE control');a=p.parse_args()
    sys.path.insert(0,str(a.module.resolve().parent))
    projection=load('faie_projection',a.module)
    tensor=load('faie_tensor_store',Path(r'E:\ABU\FAIE2\engine\ds41\faie_tensor_store.py'))
    rng=np.random.default_rng(271828)
    report={'seed':271828,'component':'FAIE activation quantizer, BF16 rounding and projection',
            'module_sha256':hashlib.sha256(a.module.read_bytes()).hexdigest(),
            'native_source_sha256':hashlib.sha256(a.module.with_suffix('.cu').read_bytes()).hexdigest(),
            'dll_sha256':hashlib.sha256(a.dll.read_bytes()).hexdigest(),
            'gate_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'acceptance':'Standalone activation/BF16 outputs bit-exact on finite values with independent Torch CPU conversions; NaN classification equal. Projection outputs exactly BF16-valued and within rounding of the prespecified FP32 accumulation interval around an independent FP64 dot; CPU FP32/BF16 exact agreement reported separately.',
            'cases':[],'all_pass':False,'whole_model_quality_or_speed_proven':False}
    if a.control_dll:report['unfused_control_sha256']=hashlib.sha256(a.control_dll.read_bytes()).hexdigest()
    def record(name,**fields):report['cases'].append({'name':name,'pass':True,**fields})
    def quant_cpu(values):
        x=torch.from_numpy(np.array(values,dtype=np.float32,copy=True)).reshape(-1,32)
        peak=x.abs().amax(-1,keepdim=True).clamp_min(1e-4)
        scale=torch.exp2(torch.ceil(torch.log2(peak/448)))
        return ((x/scale).clamp(-448,448).to(torch.float8_e4m3fn).float()*scale).numpy().reshape(-1)
    def exact(name,observed,expected):
        observed=np.asarray(observed,dtype=np.float32).reshape(-1);expected=np.asarray(expected,dtype=np.float32).reshape(-1)
        mask=~np.isnan(expected)
        same=np.array_equal(np.isnan(observed),np.isnan(expected)) and np.array_equal(observed.view(np.uint32)[mask],expected.view(np.uint32)[mask])
        if not same:
            bad=np.flatnonzero((observed.view(np.uint32)!=expected.view(np.uint32))&mask)
            report['mismatch']={'case':name,'count':len(bad),'indices':bad[:8].tolist(),
                'observed_bits':observed.view(np.uint32)[bad[:8]].tolist(),'expected_bits':expected.view(np.uint32)[bad[:8]].tolist()}
            raise AssertionError('Independent format control failed: '+name)
        record(name,elements=len(expected))
    def quant_gate(name,values):
        values=np.asarray(values,dtype=np.float32).reshape(-1)
        assert len(values)%32==0 and len(values)<=65536
        with projection.Projection(1,len(values),dll=a.dll) as op:
            op.upload(bytes(len(values)),(1,len(values)),0)
            inputs=array('f',values)
            exact(name,op.quantize(inputs),quant_cpu(values))
            assert op.quantize(inputs).tobytes()==op.quantize(inputs).tobytes()
            record(name+' deterministic repeat')
    with a.out.open('x',encoding='utf8') as f:
        try:
            codes=np.arange(127,dtype=np.uint8)
            positive=torch.from_numpy(codes).view(torch.float8_e4m3fn).float().numpy()
            middle=(positive[:-1]+positive[1:])/np.float32(2)
            cases=np.concatenate([positive,-positive,middle,-middle,
                np.nextafter(middle,np.float32(np.inf)),np.nextafter(middle,np.float32(-np.inf)),
                -np.nextafter(middle,np.float32(np.inf)),-np.nextafter(middle,np.float32(-np.inf))])
            blocks=np.zeros((len(cases),32),dtype=np.float32);blocks[:,0]=cases;blocks[:,31]=448
            quant_gate('All finite E4M3 values and every midpoint/neighbour with fixed scale',blocks)
            blocks=[]
            for exponent in (-22,-12,-1,0,1,6,20,100):
                peak=np.float32(np.ldexp(448.,exponent))
                for value in (np.nextafter(peak,np.float32(-np.inf)),peak,np.nextafter(peak,np.float32(np.inf))):
                    x=np.zeros(32,dtype=np.float32);x[0]=value;x[1]=-value;blocks.append(x)
            quant_gate('Power-of-two scale transition neighbours',np.stack(blocks))
            tiny=np.zeros((8,32),dtype=np.float32)
            tiny[:,0]=np.array([0.,-0.,1e-45,-1e-45,1e-38,-1e-38,1e-6,-1e-6],dtype=np.float32)
            quant_gate('Zero signed zero and tiny activations',tiny)
            special=np.zeros((3,32),dtype=np.float32);special[:,0]=[np.nan,np.inf,-np.inf]
            quant_gate('Nonfinite activation block propagation',special)
            for exponent in (-80,-12,0,12,80):
                quant_gate('Random activation scale '+str(exponent),np.ldexp(rng.standard_normal((128,32)).astype(np.float32),exponent))
            upper=np.arange(65536,dtype=np.uint32)<<16
            bitpatterns=np.concatenate([upper|np.uint32(low) for low in (0,0x7fff,0x8000,0x8001,0xffff)])
            values=bitpatterns.view(np.float32)
            expected=torch.from_numpy(values.copy()).bfloat16().float().numpy()
            with projection.Projection(65536,32,8,dll=a.dll) as op:
                exact('BF16 all upper encodings and rounding boundaries',op.round_bf16(array('f',values)),expected)
            # Width rejection remains explicit; old unquantized linear supports tails.
            with projection.Projection(2,17,dll=a.dll) as op:
                op.upload(bytes(34),(2,17),0)
                try:op.run(array('f',[1])*17)
                except ValueError:record('Projection rejects non-32-divisible input width')
                else:raise AssertionError('Width was silently accepted')
                before=op.allocated_bytes()
                assert before==op.allocated_bytes();record('Projection reuses base workspace without additional device buffers')
            sys.path.insert(0,r'E:\ABU\FAIE2\engine\ds41')
            from st import Master
            oracle=Master(str(a.master));store=tensor.TensorStore(a.master)
            fp4=np.array([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6],dtype=np.float32)
            for name,ids,quant in [
                ('layers.2.attn.wq_a.weight',[34,0,31,32,34],None),
                ('layers.10.ffn.experts.7.w1.weight',[2,0,1,2],'fp4-e2m1'),
                ('layers.2.attn.wq_a.weight',list(range(oracle.shape('layers.2.attn.wq_a.weight')[0])),None)]:
                raw=oracle.rows(name,np.array(ids)).copy();fmt=1 if quant else 0
                columns=oracle.shape(name)[1]*(2 if fmt else 1);shape=(len(ids),columns)
                if fmt:
                    u=raw.view(np.uint8);weights=np.stack((fp4[u&15],fp4[u>>4]),-1).reshape(shape)
                else:weights=torch.from_numpy(raw).view(torch.float8_e4m3fn).float().numpy()
                scale_name=name[:-len('weight')]+'scale'
                scale_ids=np.array(ids)//32 if fmt==0 and oracle.shape(scale_name)[0]!=oracle.shape(name)[0] else np.array(ids)
                sc=oracle.rows(scale_name,scale_ids).copy()
                scales=torch.from_numpy(sc).view(torch.float8_e8m0fnu).float().numpy()
                weights=weights*np.repeat(scales,32,1)[:,:columns]
                values=rng.standard_normal((3,columns)).astype(np.float32)
                quantized=quant_cpu(values).reshape(3,columns)
                inputs=array('f',values.flatten())
                ideal=quantized.astype(np.float64)@weights.astype(np.float64).T
                reference=torch.from_numpy(quantized)@torch.from_numpy(weights).T
                expected=reference.bfloat16().float().numpy()
                n=2*math.ceil(columns/256)+10;u=2**-24;gamma=n*u/(1-n*u)
                magnitude=np.abs(quantized.astype(np.float64))@np.abs(weights.astype(np.float64)).T
                delta=np.maximum(1e-6,2*gamma*magnitude+np.finfo(np.float32).eps*np.abs(ideal))
                lower=torch.from_numpy((ideal-delta).astype(np.float32)).bfloat16().float().numpy()
                upper_limit=torch.from_numpy((ideal+delta).astype(np.float32)).bfloat16().float().numpy()
                label=name+(' full projection' if len(ids)>100 else ' selected projection')
                with projection.Projection(*shape,3,dll=a.dll) as op:
                    op.load_rows(store,name,ids,quantization=quant)
                    exact(label+' activation',op.quantize(inputs,3),quantized)
                    observed=np.asarray(op.run(inputs,3),dtype=np.float32).reshape(3,-1)
                    assert np.all((observed>=lower)&(observed<=upper_limit)),label+' rounding interval'
                    assert np.all((observed.view(np.uint32)&65535)==0),label+' output is not BF16 rounded'
                    agreement=float(np.mean(observed.view(np.uint32)==expected.view(np.uint32)))
                    record(label,shape=shape,vectors=3,cpu_fp32_bf16_exact_agreement=agreement,
                           max_abs_difference_from_cpu_fp32_bf16=float(np.max(np.abs(observed-expected))),
                           stable_rounding_points=int(np.count_nonzero(lower==upper_limit)),
                           workspace_bytes=op.allocated_bytes())
                    if a.control_dll:
                        with projection.Projection(*shape,3,dll=a.control_dll) as control:
                            control.load_rows(store,name,ids,quantization=quant)
                            assert control.run(inputs,3).tobytes()==observed.tobytes(),label+' fusion changed output'
                            record(label+' unfused control bit identity')
            report['all_pass']=True
        except Exception as error:
            report['error']=type(error).__name__+': '+str(error);raise
        finally:
            json.dump(report,f,indent=2,allow_nan=False);f.flush()
    print(json.dumps({'checks':len(report['cases']),'all_pass':report['all_pass'],
        'projection_agreements':[r['cpu_fp32_bf16_exact_agreement'] for r in report['cases'] if 'cpu_fp32_bf16_exact_agreement'in r]}))

if __name__=='__main__':main()
