"""Original FAIE RoPE and bounded shared-latent window attention adapter.

Python standard library + own FAIE/CUDA runtime. Positions are arithmetic inputs;
testing a large position does not prove a corresponding model context capacity.
"""
from array import array
import ctypes
import math
from pathlib import Path
import threading


def rope_frequencies(rotary,base,original=0,factor=1.,beta_fast=32.,beta_slow=1.):
    if type(rotary)is not int or rotary<2 or rotary%2:raise ValueError('Invalid rotary width')
    for value in (base,factor,beta_fast,beta_slow):
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:raise ValueError('Invalid frequency parameter')
    if base<=1 or type(original)is not int or original<0:raise ValueError('Invalid frequency base/length')
    if original:
        denominator=2*math.log(base)
        lo=max(math.floor(rotary*math.log(original/(beta_fast*2*math.pi))/denominator),0)
        hi=min(math.ceil(rotary*math.log(original/(beta_slow*2*math.pi))/denominator),rotary-1)
    result=array('d')
    for pair in range(rotary//2):
        frequency=1./(base**(2.*pair/rotary))
        if original:
            ramp=max(0.,min(1.,(pair-lo)/max(hi-lo,1e-3)));smooth=1.-ramp
            frequency=frequency/factor*(1.-smooth)+frequency*smooth
        result.append(frequency)
    return result


class AttentionOps:
    def __init__(self,capacity,heads,dimension,device=1,dll=None):
        for value,limit in [(capacity,256),(heads,128),(dimension,1024)]:
            if type(value)is not int or not 1<=value<=limit:raise ValueError('Invalid attention capacity')
        if dimension<2 or dimension%2:raise ValueError('Head dimension must be positive/even')
        total=4*(capacity*dimension*(2*heads+1)+heads)+8*(dimension//2)+8*capacity
        if total>64*1024*1024:raise ValueError('Attention workspace exceeds byte budget')
        self.capacity=capacity;self.heads=heads;self.dimension=dimension;self.lock=threading.RLock()
        self.handle=ctypes.c_void_p();self.rope_ready=False;self.sink_ready=False
        self.library=ctypes.CDLL(str(Path(dll or Path(__file__).with_suffix('.dll')).resolve()))
        def api(name,args):
            fn=getattr(self.library,name);fn.argtypes=args;fn.restype=ctypes.c_int;return fn
        v=ctypes.c_void_p;s=ctypes.c_size_t;i=ctypes.c_int
        self.create=api('faie_attention_create',[i,i,i,i,ctypes.POINTER(v)])
        self.configure_fn=api('faie_rope_configure',[v,v,s])
        self.rope_fn=api('faie_rope_run',[v,v,s,v,s,v,s,i,i,i,i])
        self.sink_fn=api('faie_attention_sink',[v,v,s])
        self.attend_fn=api('faie_attention_run',[v,v,s,v,s,v,s,i,i])
        self.quantize_kv_fn=api('faie_attention_quantize_kv',[v,v,s,v,s,i])
        self.bytes_fn=api('faie_attention_bytes',[v,ctypes.POINTER(s)])
        self.destroy=api('faie_attention_destroy',[ctypes.POINTER(v)])
        self._check(self.create(device,capacity,heads,dimension,ctypes.byref(self.handle)))
    @staticmethod
    def _check(code):
        if code:raise RuntimeError('FAIE attention operation failed: '+str(code))
    def _open(self):
        if not self.handle.value:raise RuntimeError('Attention workspace is closed')
    @staticmethod
    def _f32(values,count):
        if not isinstance(values,array) or values.typecode!='f' or values.itemsize!=4:raise TypeError('Expected float32 array')
        if len(values)!=count:raise ValueError('Array shape does not match operation')
        return (ctypes.c_float*count).from_buffer(values)
    def _tokens(self,tokens):
        if type(tokens)is not int or not 1<=tokens<=self.capacity:raise ValueError('Invalid token count')
    def configure_rope(self,rotary,base,original=0,factor=1.,beta_fast=32.,beta_slow=1.):
        with self.lock:
            self._open();self.rope_ready=False
            frequencies=rope_frequencies(rotary,base,original,factor,beta_fast,beta_slow)
            if rotary>self.dimension:raise ValueError('Rotary width exceeds head dimension')
            source=(ctypes.c_double*len(frequencies)).from_buffer(frequencies)
            self._check(self.configure_fn(self.handle,source,len(frequencies)));self.rope_ready=True
    def rotate(self,inputs,positions,heads=None,inverse=False,rounded=True,round_all=False):
        with self.lock:
            self._open()
            if not self.rope_ready:raise RuntimeError('RoPE frequencies are not configured')
            heads=self.heads if heads is None else heads
            if type(heads)is not int or not 1<=heads<=self.heads:raise ValueError('Invalid head count')
            if not isinstance(positions,array) or positions.typecode!='q' or positions.itemsize!=8:raise TypeError('Expected int64 positions')
            tokens=len(positions);self._tokens(tokens)
            if any(value<0 or value>2147483647 for value in positions):raise ValueError('Position outside arithmetic admission range')
            if type(inverse)is not bool or type(rounded)is not bool or type(round_all)is not bool:raise ValueError('RoPE flags must be boolean')
            if round_all and not rounded:raise ValueError('Full rounding requires rounding enabled')
            count=tokens*heads*self.dimension;source=self._f32(inputs,count)
            output=array('f',[0])*count;target=self._f32(output,count)
            pos=(ctypes.c_longlong*tokens).from_buffer(positions)
            mode=2 if round_all else int(rounded)
            self._check(self.rope_fn(self.handle,source,count,pos,tokens,target,count,tokens,heads,int(inverse),mode))
            return output
    def quantize_kv(self,inputs,tokens):
        with self.lock:
            self._open();self._tokens(tokens)
            if self.dimension%32:raise ValueError('KV quantization width must be divisible by 32')
            count=tokens*self.dimension;source=self._f32(inputs,count);result=array('f',[0])*count
            self._check(self.quantize_kv_fn(self.handle,source,count,self._f32(result,count),count,tokens))
            return result
    def upload_sink(self,sink):
        with self.lock:
            self._open();self.sink_ready=False
            self._check(self.sink_fn(self.handle,self._f32(sink,self.heads),len(sink)));self.sink_ready=True
    def attend(self,queries,kv,tokens,window):
        with self.lock:
            self._open();self._tokens(tokens)
            if not self.sink_ready:raise RuntimeError('Attention sinks are not uploaded')
            if type(window)is not int or not 1<=window<=1048576:raise ValueError('Invalid attention window')
            count=tokens*self.heads*self.dimension
            q=self._f32(queries,count);k=self._f32(kv,tokens*self.dimension)
            output=array('f',[0])*count
            self._check(self.attend_fn(self.handle,q,count,k,len(kv),self._f32(output,count),count,tokens,window))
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
