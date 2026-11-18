"""Original BF16 router projection and bounded standard-library score selection.

Tie behavior is explicit: lower expert index wins. Near-tie differences from
other top-k implementations require task-level evaluation, not assumed parity.
"""
from array import array
from dataclasses import dataclass
import ctypes,math,struct
from pathlib import Path
from faie_quant_linear import QuantizedLinear

class BFloatRouter(QuantizedLinear):
    def __init__(self,rows,columns,max_vectors=1,device=1,dll=None):
        if type(rows)is not int or not 1<=rows<=32768:raise ValueError('Invalid router capacity')
        super().__init__(rows*2,columns,max_vectors,device=device,dll=dll or Path(__file__).with_suffix('.dll'))
        self.logical_rows=rows
        self.upload_fn=self.library.faie_router_upload
        self.upload_fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int,ctypes.c_int];self.upload_fn.restype=ctypes.c_int
        self.run_fn=self.library.faie_router_run
        self.run_fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int];self.run_fn.restype=ctypes.c_int
    def upload(self,raw,shape):
        with self.lock:
            self._open();self.ready=False;self.shape=None
            if not isinstance(shape,tuple) or len(shape)!=2 or any(type(v)is not int or v<1 for v in shape):raise ValueError('Invalid router shape')
            rows,columns=shape
            if rows>self.logical_rows or columns>self.capacity[1]:raise ValueError('Router exceeds capacity')
            if not isinstance(raw,bytes) or len(raw)!=rows*columns*2:raise ValueError('Expected BF16 weight bytes')
            source=ctypes.create_string_buffer(raw,len(raw))
            self._check(self.upload_fn(self.handle,source,len(raw),rows,columns));self.shape=shape;self.ready=True
    def load_rows(self,store,name,row_ids):
        with self.lock:
            self._open();self.ready=False;self.shape=None
            info=store.info(name)
            if info.dtype!='BF16' or len(info.shape)!=2:raise ValueError('Router requires BF16 matrix')
            if not isinstance(row_ids,(list,tuple,range)) or not 1<=len(row_ids)<=self.logical_rows:raise ValueError('Invalid router rows')
            if info.shape[1]>self.capacity[1]:raise ValueError('Router width exceeds capacity')
            self.upload(store.read_rows(name,row_ids).raw,(len(row_ids),info.shape[1]))

def f32(value):return struct.unpack('<f',struct.pack('<f',value))[0]

@dataclass(frozen=True)
class Routes:
    indices:tuple
    weights:tuple
    selection_margin:tuple

def select_routes(logits,bias,experts,top_k=6,route_scale=1.5):
    if type(experts)is not int or not 1<=experts<=4096:raise ValueError('Invalid expert count')
    if type(top_k)is not int or not 1<=top_k<=experts:raise ValueError('Invalid selected count')
    if not isinstance(logits,array) or logits.typecode!='f' or not len(logits) or len(logits)%experts or len(logits)>8*experts:raise ValueError('Invalid router logits')
    if not isinstance(bias,array) or bias.typecode!='f' or len(bias)!=experts:raise ValueError('Invalid router bias')
    if isinstance(route_scale,bool) or not isinstance(route_scale,(int,float)) or not math.isfinite(route_scale) or not 0<route_scale<=100:raise ValueError('Invalid route scale')
    if any(not math.isfinite(v) for v in logits) or any(not math.isfinite(v) for v in bias):raise ValueError('Nonfinite routing input')
    indices=[];weights=[];margins=[]
    for offset in range(0,len(logits),experts):
        # Stable softplus avoids overflow for large positive logits.
        scores=[f32(math.sqrt(x if x>20 else math.log1p(math.exp(x)))) for x in logits[offset:offset+experts]]
        adjusted=[f32(s+b) for s,b in zip(scores,bias)]
        order=sorted(range(experts),key=lambda e:(-adjusted[e],e));chosen=order[:top_k]
        total=f32(sum(scores[e] for e in chosen))
        if total==0:raise ValueError('All selected routing scores underflowed')
        selected=tuple(f32(f32(scores[e]/f32(total+1e-20))*route_scale) for e in chosen)
        if any(not math.isfinite(v) for v in selected):raise ValueError('Nonfinite routing result')
        indices.append(tuple(chosen));weights.append(selected)
        margins.append(adjusted[order[top_k-1]]-adjusted[order[top_k]] if top_k<experts else math.inf)
    return Routes(tuple(indices),tuple(weights),tuple(margins))
