"""Original FAIE RMSNorm and four-stream hyper-connection runtime adapter.

Python standard library + FAIE/CUDA/MSVC native component. This is not a model
server or a semantic-training implementation. Read tickets protect state reuse.
"""
from array import array
import ctypes
from dataclasses import dataclass
import math
from pathlib import Path
import struct
import threading


@dataclass(frozen=True)
class HCRead:
    owner:object
    ticket:int
    tokens:int
    dimension:int
    pre:array
    post:array
    comb:array
    x:array


class CoreOps:
    def __init__(self,dimension,capacity=1,device=1,streams=4,dll=None):
        if streams!=4:raise ValueError('This component implements exactly four HC streams')
        if type(dimension)is not int or not 1<=dimension<=8192:raise ValueError('Invalid dimension')
        if type(capacity)is not int or not 1<=capacity<=8:raise ValueError('Invalid token capacity')
        self.dimension=dimension;self.capacity=capacity;self.owner=object();self.lock=threading.RLock()
        self.handle=ctypes.c_void_p();self.hc_ready=False;self.norm_ready=False
        self.library=ctypes.CDLL(str(Path(dll or Path(__file__).with_suffix('.dll')).resolve()))
        def api(name,args):
            fn=getattr(self.library,name);fn.argtypes=args;fn.restype=ctypes.c_int;return fn
        v=ctypes.c_void_p;s=ctypes.c_size_t;i=ctypes.c_int;f=ctypes.c_float;u=ctypes.c_ulonglong
        self.create=api('faie_core_create',[i,i,i,ctypes.POINTER(v)])
        self.hc_upload_fn=api('faie_hc_upload',[v,v,s])
        self.hc_read_fn=api('faie_hc_read',[v,v,s,i,f,f,i,v,v,v,v,s,ctypes.POINTER(u)])
        self.hc_post_fn=api('faie_hc_post',[v,u,v,s,v,s,v,s,i])
        self.hc_pool_fn=api('faie_hc_pool_carried',[v,u,v,s,v,s,i])
        self.norm_upload_fn=api('faie_norm_upload',[v,v,s])
        self.norm_run_fn=api('faie_norm_run',[v,v,s,v,s,i,f,i])
        self.bytes_fn=api('faie_core_bytes',[v,ctypes.POINTER(s)])
        self.destroy=api('faie_core_destroy',[ctypes.POINTER(v)])
        self._check(self.create(device,dimension,capacity,ctypes.byref(self.handle)))

    @staticmethod
    def _check(code):
        if code:raise RuntimeError('FAIE core operation failed: '+str(code))
    def _open(self):
        if not self.handle.value:raise RuntimeError('Core workspace is closed')
    @staticmethod
    def _buffer(values,count):
        if not isinstance(values,array) or values.typecode!='f' or values.itemsize!=4:raise TypeError('Expected float32 array')
        if len(values)!=count:raise ValueError('Array length does not match operation')
        return (ctypes.c_float*count).from_buffer(values)
    @staticmethod
    def _positive(value):
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
            raise ValueError('Epsilon must be finite and positive')
    def _tokens(self,tokens):
        if type(tokens)is not int or not 1<=tokens<=self.capacity:raise ValueError('Invalid token count')

    def upload_hc(self,parameters):
        with self.lock:
            self._open();self.hc_ready=False
            source=self._buffer(parameters,96*self.dimension+27)
            self._check(self.hc_upload_fn(self.handle,source,len(parameters)));self.hc_ready=True

    def load_hc(self,store,prefix):
        info=store.info(prefix+'_fn')
        if info.dtype!='F32' or info.shape!=(24,4*self.dimension):raise ValueError('HC matrix does not match this component')
        values=store.decode_rows(prefix+'_fn',range(24)).values
        for suffix,size in [('_base',24),('_scale',3)]:
            item=store.info(prefix+suffix)
            if item.dtype!='F32' or item.shape!=(size,):raise ValueError('Invalid HC parameter vector')
            raw=store.read_rows(prefix+suffix,range(size)).raw
            values.extend(v[0] for v in struct.iter_unpack('<f',raw))
        self.upload_hc(values)

    def read(self,h,tokens=1,norm_epsilon=1e-20,hc_epsilon=1e-6,iterations=20,pool_current=True):
        with self.lock:
            self._open();self._tokens(tokens);self._positive(norm_epsilon);self._positive(hc_epsilon)
            if hc_epsilon>=1 or type(iterations)is not int or not 1<=iterations<=100:raise ValueError('Invalid HC transform settings')
            if not self.hc_ready:raise RuntimeError('HC parameters are not uploaded')
            if type(pool_current)is not bool:raise ValueError('Pooling flag must be boolean')
            source=self._buffer(h,tokens*4*self.dimension)
            pre=array('f',[0])*(tokens*4);post=array('f',[0])*(tokens*4);comb=array('f',[0])*(tokens*16)
            x=array('f',[0])*(tokens*self.dimension) if pool_current else array('f');ticket=ctypes.c_ulonglong()
            self._check(self.hc_read_fn(self.handle,source,len(h),tokens,norm_epsilon,hc_epsilon,iterations,
                self._buffer(pre,len(pre)),self._buffer(post,len(post)),self._buffer(comb,len(comb)),self._buffer(x,len(x)) if pool_current else None,len(x),ctypes.byref(ticket)))
            return HCRead(self.owner,ticket.value,tokens,self.dimension,pre,post,comb,x)

    def pool(self,state,carried_pre):
        with self.lock:
            self._open()
            if not isinstance(state,HCRead) or state.owner is not self.owner or state.dimension!=self.dimension:
                raise ValueError('HC read state belongs to another workspace')
            self._tokens(state.tokens);weights=self._buffer(carried_pre,state.tokens*4)
            output=array('f',[0])*(state.tokens*self.dimension)
            self._check(self.hc_pool_fn(self.handle,state.ticket,weights,len(carried_pre),self._buffer(output,len(output)),len(output),state.tokens))
            return output

    def post(self,state,branch,residual):
        with self.lock:
            self._open()
            if not isinstance(state,HCRead) or state.owner is not self.owner or state.dimension!=self.dimension:
                raise ValueError('HC read state belongs to another workspace')
            self._tokens(state.tokens);count=state.tokens*self.dimension
            branch_buffer=self._buffer(branch,count);residual_buffer=self._buffer(residual,count*4)
            output=array('f',[0])*(count*4)
            self._check(self.hc_post_fn(self.handle,state.ticket,branch_buffer,len(branch),residual_buffer,len(residual),
                                      self._buffer(output,len(output)),len(output),state.tokens))
            return output

    def upload_norm(self,weights):
        with self.lock:
            self._open();self.norm_ready=False
            self._check(self.norm_upload_fn(self.handle,self._buffer(weights,self.dimension),len(weights)))
            self.norm_ready=True

    def load_norm(self,store,name):
        info=store.info(name)
        if info.shape!=(self.dimension,) or info.dtype not in ('F32','BF16'):raise ValueError('Unsupported normalization vector')
        raw=store.read_rows(name,range(self.dimension)).raw
        if info.dtype=='F32':values=array('f',(v[0] for v in struct.iter_unpack('<f',raw)))
        else:values=array('f',(struct.unpack('<f',struct.pack('<I',v[0]<<16))[0] for v in struct.iter_unpack('<H',raw)))
        self.upload_norm(values)

    def norm(self,inputs,tokens=1,epsilon=1e-20,rounded=True):
        with self.lock:
            self._open();self._tokens(tokens);self._positive(epsilon)
            if type(rounded)is not bool:raise ValueError('Rounding flag must be boolean')
            if not self.norm_ready:raise RuntimeError('Normalization parameters are not uploaded')
            source=self._buffer(inputs,tokens*self.dimension);output=array('f',[0])*len(inputs)
            self._check(self.norm_run_fn(self.handle,source,len(inputs),self._buffer(output,len(output)),len(output),tokens,epsilon,int(rounded)))
            return output

    def allocated_bytes(self):
        with self.lock:
            self._open();result=ctypes.c_size_t();self._check(self.bytes_fn(self.handle,ctypes.byref(result)));return result.value
    def close(self):
        if not hasattr(self,'lock'):return
        with self.lock:
            if self.handle.value:self._check(self.destroy(ctypes.byref(self.handle)))
    def __enter__(self):self._open();return self
    def __exit__(self,*args):self.close()
    def __del__(self):
        try:self.close()
        except Exception:pass
