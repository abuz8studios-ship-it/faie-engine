"""Original expert arithmetic; no routing, expert scheduling or complete MoE yet."""
from array import array
import ctypes,math,threading
from pathlib import Path
from faie_projection import Projection

class ExpertDown(Projection):
    def __init__(self,*args,dll=None,**kwargs):
        super().__init__(*args,dll=dll or Path(__file__).with_suffix('.dll'),**kwargs)
        self.run_fn=self.library.faie_expert_down
        self.run_fn.argtypes=self.quantize_fn.argtypes;self.run_fn.restype=ctypes.c_int

class ExpertActivation:
    def __init__(self,columns,max_vectors=1,device=1,dll=None):
        if type(columns)is not int or not 1<=columns<=8192:raise ValueError('Invalid activation width')
        if type(max_vectors)is not int or not 1<=max_vectors<=8:raise ValueError('Invalid vector capacity')
        self.lock=threading.RLock();self.handle=ctypes.c_void_p();self.capacity=(columns,columns,max_vectors)
        self.library=ctypes.CDLL(str(Path(dll or Path(__file__).with_suffix('.dll')).resolve()))
        self.create=self.library.faie_expert_activation_create
        self.create.argtypes=[ctypes.c_int]*3+[ctypes.POINTER(ctypes.c_void_p)];self.create.restype=ctypes.c_int
        self.bytes_fn=self.library.faie_expert_activation_bytes
        self.bytes_fn.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_size_t)];self.bytes_fn.restype=ctypes.c_int
        self.destroy=self.library.faie_expert_activation_destroy
        self.destroy.argtypes=[ctypes.POINTER(ctypes.c_void_p)];self.destroy.restype=ctypes.c_int
        self.activation_fn=self.library.faie_expert_activation
        self.activation_fn.argtypes=[ctypes.c_void_p]*5+[ctypes.c_size_t,ctypes.c_int,ctypes.c_int,ctypes.c_float]
        self.activation_fn.restype=ctypes.c_int
        self._check(self.create(device,columns,max_vectors,ctypes.byref(self.handle)))
    _check=staticmethod(Projection._check)
    _open=Projection._open
    allocated_bytes=Projection.allocated_bytes
    def close(self):
        if not hasattr(self,'lock'):return
        with self.lock:
            if self.handle.value:self._check(self.destroy(ctypes.byref(self.handle)))
    __enter__=Projection.__enter__
    __exit__=Projection.__exit__
    __del__=Projection.__del__
    def process(self,gates,up,vectors=1,routing=None,limit=10.):
        with self.lock:
            self._open()
            if type(vectors)is not int or not 1<=vectors<=self.capacity[2]:raise ValueError('Invalid vector count')
            if isinstance(limit,bool) or not isinstance(limit,(float,int)) or not math.isfinite(limit) or limit<=0:raise ValueError('Invalid clipping limit')
            # F32 conversion must also stay finite and positive.
            limit=ctypes.c_float(limit).value
            if not math.isfinite(limit) or limit<=0:raise ValueError('Limit outside float32 range')
            count=vectors*self.capacity[1]
            def ptr(x,n):
                if not isinstance(x,array) or x.typecode!='f' or x.itemsize!=4:raise TypeError('Expected float32 array')
                if len(x)!=n:raise ValueError('Expert input shape mismatch')
                return (ctypes.c_float*n).from_buffer(x)
            g=ptr(gates,count);u=ptr(up,count);r=ptr(routing,vectors) if routing is not None else None
            if routing is not None and any(not math.isfinite(v) or v<0 for v in routing):raise ValueError('Invalid routing weights')
            output=array('f',[0])*count
            self._check(self.activation_fn(self.handle,g,u,r,ptr(output,count),count,self.capacity[1],vectors,limit))
            return output
