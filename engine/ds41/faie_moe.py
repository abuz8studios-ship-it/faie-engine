"""Original bounded row-streamed MoE assembly; Python standard library runtime.

No model generation, training or production integration. Expert weights are read
on demand; there is no speed claim for this memory-bounded reference schedule.
"""
from array import array
from dataclasses import dataclass
import math,struct,threading
from pathlib import Path
from faie_tensor_store import TensorStore
from faie_projection import Projection
from faie_expert_ops import ExpertDown,ExpertActivation
from faie_router import BFloatRouter,select_routes,f32

def bf16(value):
    bits=struct.unpack('<I',struct.pack('<f',value))[0]
    if bits&0x7fffffff>0x7f800000:bits=(bits&0xffff0000)|0x400000
    else:bits=(bits+0x7fff+((bits>>16)&1))&0xffff0000
    return struct.unpack('<f',struct.pack('<I',bits))[0]

@dataclass(frozen=True)
class MoEResult:
    output:array
    routes:object
    experts_executed:int

class MoE:
    def __init__(self,master,layer=0,capacity=1,device=1,dll_directory=None,chunk_rows=1024):
        import json
        self.lock=threading.RLock();self.closed=False;self.router=self.up=self.down=self.activation=None
        if type(layer)is not int or layer<0:raise ValueError('Invalid layer')
        if type(capacity)is not int or not 1<=capacity<=8:raise ValueError('Invalid capacity')
        if type(chunk_rows)is not int or not 1<=chunk_rows<=1024:raise ValueError('Invalid chunk limit')
        self.store=TensorStore(master);self.capacity=capacity;self.prefix=f'layers.{layer}.ffn.'
        config=json.loads((Path(master)/'config.json').read_text(encoding='utf8'))['text_config']
        if not 0<=layer<config['num_hidden_layers']:raise ValueError('Layer outside checkpoint')
        self.dimension=config['hidden_size'];self.intermediate=config['moe_intermediate_size']
        self.experts=config['n_routed_experts'];self.selected=config['num_experts_per_tok']
        self.scale=config['routed_scaling_factor'];self.limit=config['swiglu_limit'];self.chunk_rows=chunk_rows
        directory=Path(dll_directory or Path(__file__).parent)
        try:
            self.router=BFloatRouter(self.experts,self.dimension,capacity,device=device,dll=directory/'faie_router.dll')
            self.router.load_rows(self.store,self.prefix+'gate.weight',range(self.experts))
            info=self.store.info(self.prefix+'gate.bias')
            if info.dtype!='F32' or info.shape!=(self.experts,):raise ValueError('Unsupported router bias')
            self.bias=array('f');self.bias.frombytes(self.store.read_rows(self.prefix+'gate.bias',range(self.experts)).raw)
            self.up=Projection(chunk_rows,self.dimension,capacity,device=device,dll=directory/'faie_projection.dll')
            self.down=ExpertDown(chunk_rows,self.intermediate,capacity,device=device,dll=directory/'faie_expert_ops.dll')
            self.activation=ExpertActivation(self.intermediate,capacity,device=device,dll=directory/'faie_expert_ops.dll')
        except Exception:self.close();raise
    def _open(self):
        if self.closed:raise RuntimeError('MoE is closed')
    @staticmethod
    def _cancel(cancel):
        if cancel is not None and cancel.is_set():raise InterruptedError('MoE cancelled between operations')
    def _project(self,name,inputs,vectors,operation,cancel):
        info=self.store.info(name)
        if len(info.shape)!=2:raise ValueError('Expert needs a matrix')
        quant='fp4-e2m1' if info.dtype=='I8' else None
        columns=info.shape[1]*(2 if quant else 1);rows=info.shape[0]
        if info.dtype not in ('I8','F8_E4M3') or columns!=len(inputs)//vectors:raise ValueError('Unsupported expert storage/shape')
        if rows*vectors*4>self.store.limits.output_bytes:raise ValueError('Expert output exceeds budget')
        result=array('f',[0])*(rows*vectors)
        for start in range(0,rows,self.chunk_rows):
            self._cancel(cancel);stop=min(rows,start+self.chunk_rows);count=stop-start
            operation.load_rows(self.store,name,range(start,stop),quantization=quant)
            block=operation.run(inputs,vectors);self._cancel(cancel)
            for v in range(vectors):result[v*rows+start:v*rows+stop]=block[v*count:(v+1)*count]
        return result
    def _expert(self,prefix,inputs,vectors,routing,cancel):
        gates=self._project(prefix+'w1.weight',inputs,vectors,self.up,cancel)
        up=self._project(prefix+'w3.weight',inputs,vectors,self.up,cancel)
        self._cancel(cancel);hidden=self.activation.process(gates,up,vectors,routing,self.limit)
        return self._project(prefix+'w2.weight',hidden,vectors,self.down,cancel)
    def process(self,inputs,vectors=1,cancel=None):
        with self.lock:
            self._open()
            if type(vectors)is not int or not 1<=vectors<=self.capacity:raise ValueError('Invalid vector count')
            if not isinstance(inputs,array) or inputs.typecode!='f' or len(inputs)!=vectors*self.dimension:raise ValueError('Invalid MoE input')
            if any(not math.isfinite(v) for v in inputs):raise ValueError('Nonfinite MoE input')
            if cancel is not None and not isinstance(cancel,threading.Event):raise TypeError('Cancellation needs an Event')
            self._cancel(cancel)
            routes=select_routes(self.router.run(inputs,vectors),self.bias,self.experts,self.selected,self.scale)
            result=array('f',[0])*(vectors*self.dimension);scheduled=sorted({e for ids in routes.indices for e in ids})
            for expert in scheduled:
                self._cancel(cancel);selected=[];weights=array('f');values=array('f')
                for v,ids in enumerate(routes.indices):
                    if expert in ids:
                        selected.append(v);weights.append(routes.weights[v][ids.index(expert)])
                        values.extend(inputs[v*self.dimension:(v+1)*self.dimension])
                branch=self._expert(self.prefix+f'experts.{expert}.',values,len(selected),weights,cancel)
                for j,v in enumerate(selected):
                    for k in range(self.dimension):result[v*self.dimension+k]=f32(result[v*self.dimension+k]+branch[j*self.dimension+k])
            shared=self._expert(self.prefix+'shared_experts.',inputs,vectors,None,cancel);self._cancel(cancel)
            for i in range(len(result)):result[i]=bf16(f32(result[i]+shared[i]))
            return MoEResult(result,routes,len(scheduled))
    def allocated_bytes(self):
        with self.lock:self._open();return sum(op.allocated_bytes() for op in [self.router,self.up,self.down,self.activation])
    def close(self):
        if not hasattr(self,'lock'):return
        with self.lock:
            self.closed=True
            for op in [self.activation,self.down,self.up,self.router]:
                if op is not None:op.close()
    def __enter__(self):self._open();return self
    def __exit__(self,*args):self.close()
    def __del__(self):
        try:self.close()
        except Exception:pass
