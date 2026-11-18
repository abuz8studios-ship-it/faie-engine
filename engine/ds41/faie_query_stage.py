"""Original FAIE native HC -> Wq_a projection -> query RMS stage.

Partial attention input stage only. No Q-head expansion, RoPE, attention,
KV cache, MoE or model generation is implied. No Torch/NumPy runtime imports.
"""
from dataclasses import dataclass
from array import array
import json
from pathlib import Path
import threading
from faie_tensor_store import TensorStore
from faie_projection import Projection
from faie_core_ops import CoreOps


@dataclass(frozen=True)
class QueryResult:
    owner:object
    hc_state:object
    tokens:int
    pooled:object
    attention_input:object
    projected:object
    normalized:object


class QueryStage:
    def __init__(self,checkpoint,layer=0,capacity=1,device=1,dll_directory=None):
        if type(layer)is not int or layer<0:raise ValueError('Invalid layer index')
        if type(capacity)is not int or not 1<=capacity<=8:raise ValueError('Invalid token capacity')
        self.lock=threading.RLock();self.owner=object();self.closed=False;self.capacity=capacity;self.layer=layer
        self.hc=None;self.projection=None;self.norm=None
        root=Path(checkpoint).resolve();self.store=TensorStore(root)
        cfg=json.loads((root/'config.json').read_text(encoding='utf8'))['text_config']
        if cfg['hc_mult']!=4:raise ValueError('Unsupported HC stream configuration')
        self.dimension=cfg['hidden_size'];self.norm_eps=cfg['rms_norm_eps']
        self.hc_eps=cfg['hc_eps'];self.iterations=cfg['hc_sinkhorn_iters']
        self.prefix=f'layers.{layer}';weight=self.store.info(self.prefix+'.attn.wq_a.weight')
        if weight.dtype!='F8_E4M3' or len(weight.shape)!=2 or weight.shape[1]!=self.dimension:
            raise ValueError('Unsupported query projection storage/shape')
        self.query_rank=weight.shape[0]
        norm=self.store.info(self.prefix+'.attn.q_norm.weight')
        if norm.shape!=(self.query_rank,) or norm.dtype not in ('BF16','F32'):raise ValueError('Query norm shape mismatch')
        folder=Path(dll_directory or Path(__file__).parent)
        try:
            self.hc=CoreOps(self.dimension,capacity,device,dll=folder/'faie_core_ops.dll')
            self.hc.load_hc(self.store,self.prefix+'.hc_attn')
            self.hc.load_norm(self.store,self.prefix+'.attn_norm.weight')
            self.projection=Projection(self.query_rank,self.dimension,capacity,device=device,dll=folder/'faie_projection.dll')
            self.projection.load_rows(self.store,self.prefix+'.attn.wq_a.weight',range(self.query_rank))
            self.norm=CoreOps(self.query_rank,capacity,device,dll=folder/'faie_core_ops.dll')
            self.norm.load_norm(self.store,self.prefix+'.attn.q_norm.weight')
        except Exception:
            self.close();raise

    def _open(self):
        if self.closed:raise RuntimeError('Query stage is closed')

    def process(self,h,tokens=1,carried_pre=None):
        with self.lock:
            self._open()
            if type(tokens)is not int or not 1<=tokens<=self.capacity:raise ValueError('Invalid token count')
            if carried_pre is None:
                if self.layer!=0:raise ValueError('Noninitial layers require explicit carried pre gates')
                carried_pre=array('f',[1,0,0,0])*tokens
            state=self.hc.read(h,tokens,self.norm_eps,self.hc_eps,self.iterations,pool_current=False)
            pooled=self.hc.pool(state,carried_pre)
            attention_input=self.hc.norm(pooled,tokens,self.norm_eps,True)
            projected=self.projection.run(attention_input,tokens)
            normalized=self.norm.norm(projected,tokens,self.norm_eps,True)
            return QueryResult(self.owner,state,tokens,pooled,attention_input,projected,normalized)

    def apply_residual(self,result,branch,residual):
        with self.lock:
            self._open()
            if not isinstance(result,QueryResult) or result.owner is not self.owner:raise ValueError('Query result belongs to another stage')
            return self.hc.post(result.hc_state,branch,residual)

    def allocated_bytes(self):
        with self.lock:
            self._open();return sum(component.allocated_bytes() for component in (self.hc,self.projection,self.norm))

    def close(self):
        if not hasattr(self,'lock'):return
        with self.lock:
            self.closed=True;errors=[]
            for component in (self.norm,self.projection,self.hc):
                if component is not None:
                    try:component.close()
                    except Exception as error:errors.append(error)
            if errors:raise RuntimeError('Query stage cleanup failed: '+str(errors[0]))
    def __enter__(self):self._open();return self
    def __exit__(self,*args):self.close()
    def __del__(self):
        try:self.close()
        except Exception:pass
