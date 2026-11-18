"""Original first transformer layer through attention and FFN residuals.

Experimental prefill boundary only: no layer-one Engram, compressed attention,
KV reuse, later layers, generation or Arabic-trained architecture.
"""
from dataclasses import dataclass
import json,threading
from pathlib import Path
from faie_attention_block import AttentionBlock
from faie_core_ops import CoreOps
from faie_moe import MoE

@dataclass(frozen=True)
class FirstLayerResult:
    shape:tuple
    h:object
    carried_pre:object
    routes:object

class FirstLayer:
    def __init__(self,master,capacity=1,device=1,dll_directory=None):
        self.lock=threading.RLock();self.closed=False;self.attention=self.hc=self.moe=None
        cfg=json.loads((Path(master)/'config.json').read_text(encoding='utf8'))['text_config']
        if 0 in cfg['engram_layer_ids'] or cfg['compress_ratios'][0]!=0 or cfg['hc_mult']!=4:raise NotImplementedError('Unsupported first-layer contract')
        self.dimension=cfg['hidden_size'];self.capacity=capacity;self.epsilon=cfg['rms_norm_eps']
        self.hc_epsilon=cfg['hc_eps'];self.iterations=cfg['hc_sinkhorn_iters']
        directory=Path(dll_directory or Path(__file__).parent)
        try:
            self.attention=AttentionBlock(master,0,capacity,device,directory)
            self.hc=CoreOps(self.dimension,capacity,device,dll=directory/'faie_core_ops.dll')
            self.hc.load_hc(self.attention.latent.store,'layers.0.hc_ffn')
            self.hc.load_norm(self.attention.latent.store,'layers.0.ffn_norm.weight')
            self.moe=MoE(master,0,capacity,device,directory)
        except Exception:self.close();raise
    def _open(self):
        if self.closed:raise RuntimeError('First layer is closed')
    def from_token_ids(self,ids,cancel=None):
        with self.lock:
            self._open()
            if cancel is not None and not isinstance(cancel,threading.Event):raise TypeError('Cancellation needs an Event')
            attention=self.attention.from_token_ids(ids,cancel);tokens=attention.shape[0]
            if cancel is not None and cancel.is_set():raise InterruptedError('First layer cancelled before FFN')
            state=self.hc.read(attention.h,tokens,self.epsilon,self.hc_epsilon,self.iterations,pool_current=False)
            pooled=self.hc.pool(state,attention.pre_for_ffn)
            x=self.hc.norm(pooled,tokens,self.epsilon,True)
            branch=self.moe.process(x,tokens,cancel)
            if cancel is not None and cancel.is_set():raise InterruptedError('First layer cancelled before FFN residual')
            output=self.hc.post(state,branch.output,attention.h)
            return FirstLayerResult(attention.shape,output,state.pre,branch.routes)
    def allocated_bytes(self):
        with self.lock:self._open();return sum(c.allocated_bytes() for c in [self.attention,self.hc,self.moe])
    def close(self):
        if not hasattr(self,'lock'):return
        with self.lock:
            self.closed=True
            for c in [self.moe,self.hc,self.attention]:
                if c is not None:c.close()
    def __enter__(self):self._open();return self
    def __exit__(self,*args):self.close()
    def __del__(self):
        try:self.close()
        except Exception:pass
