"""Exhaustive format checks; Torch is an external test oracle, not runtime code."""
import argparse, ctypes, hashlib, json, os, struct, sys, time
from pathlib import Path
import numpy as np
import torch

def main():
    p=argparse.ArgumentParser();p.add_argument('--dll',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--device',type=int,default=1)
    p.add_argument('--master',type=Path,help='Optional existing checkpoint: read small tensor slices only')
    a=p.parse_args()
    cuda=Path(r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin')
    handles=[os.add_dll_directory(str(d)) for d in (cuda,cuda/'x64') if d.exists()]
    dll=ctypes.CDLL(str(a.dll.resolve()))
    fn=dll.faie_format_decode
    fn.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,
                 ctypes.c_void_p,ctypes.c_size_t,*[ctypes.c_int]*5]
    fn.restype=ctypes.c_int
    rows=[]
    def check(label,raw,shape,fmt,expected,scales=None,blocks=(0,0)):
        raw=np.ascontiguousarray(raw,dtype=np.uint8)
        result=np.zeros(shape,dtype=np.float32)
        sc=None if scales is None else np.ascontiguousarray(scales,dtype=np.uint8)
        code=fn(a.device,raw.ctypes.data,raw.nbytes,sc.ctypes.data if sc is not None else None,
                sc.nbytes if sc is not None else 0,result.ctypes.data,result.size,*shape,fmt,*blocks)
        expected=np.asarray(expected,dtype=np.float32).reshape(shape)
        finite=~np.isnan(expected)
        same=bool(code==0 and np.array_equal(np.isnan(result),np.isnan(expected))
                  and np.array_equal(result.view(np.uint32)[finite],expected.view(np.uint32)[finite]))
        rows.append({'case':label,'pass':same,'cuda_code':code,'elements':result.size})
        if not same: raise AssertionError(rows[-1])
    u=np.arange(256,dtype=np.uint8)
    expected8=torch.from_numpy(u.copy()).view(torch.float8_e4m3fn).float().numpy()
    expected_scale=torch.from_numpy(u.copy()).view(torch.float8_e8m0fnu).float().numpy()
    check('E4M3 all 256 patterns incl signed zero/subnormal/NaN',u,(1,256),0,expected8)
    check('E8M0 all 256 patterns incl smallest scale/NaN',u,(1,256),2,expected_scale)
    fp4=np.array([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6],dtype=np.float32)
    unpacked=np.stack((fp4[u&15],fp4[u>>4]),axis=1).flatten()
    check('E2M1 all 256 packed byte combinations',u,(1,512),1,unpacked)
    rng=np.random.default_rng(314159)
    for label,shape,fmt,blocks in [
        ('FP8 partial 32x32 tiles',(35,67),0,(32,32)),
        ('FP8 per-row blocks',(5,96),0,(1,32)),
        ('FP4 per-row blocks',(5,96),1,(1,32))]:
        r,c=shape;raw=rng.integers(0,256,size=r*c//(2 if fmt==1 else 1),dtype=np.uint8)
        if fmt==0:
            raw[(raw&127)==127]=0
            values=torch.from_numpy(raw.copy()).view(torch.float8_e4m3fn).float().numpy().reshape(shape)
        else:values=np.stack((fp4[raw&15],fp4[raw>>4]),axis=1).reshape(shape)
        br,bc=blocks;sc=rng.integers(123,132,size=((r+br-1)//br,(c+bc-1)//bc),dtype=np.uint8)
        scale_values=torch.from_numpy(sc.copy()).view(torch.float8_e8m0fnu).float().numpy()
        expanded=np.repeat(np.repeat(scale_values,br,axis=0),bc,axis=1)[:r,:c]
        check(label,raw,shape,fmt,values*expanded,sc,blocks)
    for shape,blocks in [((1,32),(1,32)),((2,34),(1,32))]:
        raw=np.zeros(shape,dtype=np.uint8);raw.flat[0]=0x80
        scales=np.full(((shape[0]+blocks[0]-1)//blocks[0],(shape[1]+blocks[1]-1)//blocks[1]),127,dtype=np.uint8)
        expected=np.zeros(shape,dtype=np.float32);expected.flat[0]=-0.
        check('scaled signed zero '+str(shape),raw,shape,0,expected,scales,blocks)
    data=(ctypes.c_ubyte*32)();out=(ctypes.c_float*32)()
    bad=[('null input',None,32,None,0,out,32,1,32,0,0,0,-1),
         ('wrong output count',data,32,None,0,out,31,1,32,0,0,0,-2),
         ('odd packed row',data,32,None,0,out,3,1,3,1,0,0,-3),
         ('short input',data,31,None,0,out,32,1,32,0,0,0,-4),
         ('bad scale layout',data,32,data,1,out,32,1,32,0,0,32,-5),
         ('wrong scale count',data,32,data,2,out,32,1,32,0,1,32,-6),
         ('absent scale pointer',data,32,None,1,out,32,1,32,0,0,0,-7)]
    for label,*args,wanted in bad:
        code=fn(a.device,*args);passed=code==wanted
        rows.append({'case':label,'pass':passed,'code':code})
        assert passed,rows[-1]
    if a.master is not None:
        sys.path.insert(0,r'E:\ABU\FAIE2\engine\ds41')
        from st import Master
        master=Master(str(a.master))
        for name,fmt,blocks in [
            ('layers.2.attn.wq_a.weight',0,(32,32)),
            ('layers.1.engram.embed.weight',0,(1,32)),
            ('layers.10.ffn.experts.7.w1.weight',1,(1,32))]:
            size=master.shape(name);r=min(size[0],35 if fmt==0 and blocks[0]==32 else 2)
            raw=master.rows(name,np.arange(r)).copy().view(np.uint8)
            c=size[1]*(2 if fmt==1 else 1)
            scale_name=name[:-len('weight')]+'scale'
            scale_rows=(r+blocks[0]-1)//blocks[0]
            sc=master.rows(scale_name,np.arange(scale_rows)).copy().view(np.uint8)
            if fmt==0:
                val=torch.from_numpy(raw.copy()).view(torch.float8_e4m3fn).float().numpy()
            else:val=np.stack((fp4[raw&15],fp4[raw>>4]),axis=-1).reshape(r,c)
            sv=torch.from_numpy(sc.copy()).view(torch.float8_e8m0fnu).float().numpy()
            expanded=np.repeat(np.repeat(sv,blocks[0],0),blocks[1],1)[:r,:c]
            check('checkpoint slice '+name,raw,(r,c),fmt,val*expanded,sc,blocks)
    report={'component':'FAIE numeric decoder; not a complete model/runtime',
            'timestamp_unix':time.time(),'device':a.device,'cases':rows,
            'all_pass':all(r['pass'] for r in rows),'dll_sha256':hashlib.sha256(a.dll.read_bytes()).hexdigest(),
            'oracle':'Installed Torch CPU dtype conversion; fixed E2M1 mathematical values',
            'note':'Synthetic correctness only; no throughput, intelligence, 3x compression or full-model claim.'}
    with a.out.open('x',encoding='utf8') as f:json.dump(report,f,indent=2)
    print(json.dumps({'passed':len(rows),'all_pass':report['all_pass']}))

if __name__=='__main__':main()
