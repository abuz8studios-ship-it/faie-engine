"""Original FAIE uncompressed attention up to the pre-output-projection latent.

No Wo_a/Wo_b, MoE, Engram, KV cache, tokenizer or generated output. Runtime uses
only Python's standard library and original FAIE native/loader components.
"""
from array import array
from dataclasses import dataclass
import json
from pathlib import Path
import struct
import threading
from faie_query_heads import QueryHeads
from faie_projection import Projection
from faie_core_ops import CoreOps
from faie_attention import AttentionOps


@dataclass(frozen=True)
class AttentionLatentResult:
    owner:object
    query_state:object
    shape:tuple
    latent:object


class AttentionLatent:
    def __init__(self,checkpoint,layer=0,capacity=1,device=1,dll_directory=None):
        self.lock=threading.RLock();self.owner=object();self.closed=False
        self.query=None;self.kv_projection=None;self.kv_norm=None;self.math=None
        root=Path(checkpoint);cfg=json.loads((root/'config.json').read_text(encoding='utf8'))['text_config']
        if type(layer)is not int or not 0<=layer<len(cfg['compress_ratios']):raise ValueError('Invalid layer')
        if cfg['compress_ratios'][layer]!=0:raise NotImplementedError('Compressed attention is not implemented in this stage')
        self.layer=layer;self.capacity=capacity;self.window=cfg['sliding_window'];self.norm_eps=cfg['rms_norm_eps']
        self.heads=cfg['num_attention_heads'];self.head_dimension=cfg['head_dim'];self.dimension=cfg['hidden_size']
        self.rotary=cfg['qk_rope_head_dim'];directory=Path(dll_directory or Path(__file__).parent)
        self.prefix=f'layers.{layer}'
        try:
            self.query=QueryHeads(root,layer,capacity,device,dll_directory=directory)
            self.store=self.query.stage.store
            info=self.store.info(self.prefix+'.attn.wkv.weight')
            if info.shape!=(self.head_dimension,self.dimension) or info.dtype!='F8_E4M3':raise ValueError('Unsupported shared-latent KV projection')
            self.kv_projection=Projection(self.head_dimension,self.dimension,capacity,device=device,dll=directory/'faie_projection.dll')
            self.kv_projection.load_rows(self.store,self.prefix+'.attn.wkv.weight',range(self.head_dimension))
            self.kv_norm=CoreOps(self.head_dimension,capacity,device,dll=directory/'faie_core_ops.dll')
            self.kv_norm.load_norm(self.store,self.prefix+'.attn.kv_norm.weight')
            self.math=AttentionOps(capacity,self.heads,self.head_dimension,device,dll=directory/'faie_attention.dll')
            self.math.configure_rope(self.rotary,cfg['rope_theta'])
            sink_name=self.prefix+'.attn.attn_sink';sink_info=self.store.info(sink_name)
            if sink_info.dtype!='F32' or sink_info.shape!=(self.heads,):raise ValueError('Unsupported attention sink vector')
            sink=array('f',(v[0] for v in struct.iter_unpack('<f',self.store.read_rows(sink_name,range(self.heads)).raw)))
            self.math.upload_sink(sink)
        except Exception:
            self.close();raise

    def _open(self):
        if self.closed:raise RuntimeError('Attention-latent stage is closed')
    def process(self,h,tokens=1,carried_pre=None,cancel=None):
        with self.lock:
            self._open()
            if cancel is not None and cancel.is_set():raise InterruptedError('Attention-latent stage cancelled')
            query=self.query.process(h,tokens,cancel=cancel,carried_pre=carried_pre)
            attention_input=query.stage_state.attention_input
            kv=self.kv_projection.run(attention_input,tokens)
            kv=self.kv_norm.norm(kv,tokens,self.norm_eps,True)
            positions=array('q',range(tokens))
            queries=self.math.rotate(query.queries,positions)
            kv=self.math.rotate(kv,positions,heads=1)
            kv=self.math.quantize_kv(kv,tokens)
            if cancel is not None and cancel.is_set():raise InterruptedError('Attention-latent stage cancelled before attention')
            latent=self.math.attend(queries,kv,tokens,self.window)
            latent=self.math.rotate(latent,positions,inverse=True,round_all=True)
            return AttentionLatentResult(self.owner,query,(tokens,self.heads,self.head_dimension),latent)

    def initial_state(self,ids,cancel=None):
        with self.lock:
            self._open()
            if self.layer!=0:raise ValueError('Embedding initialization is only valid at the first block')
            if not isinstance(ids,(list,tuple,range)) or not 1<=len(ids)<=self.capacity:raise ValueError('Invalid token ID sequence')
            if cancel is not None and cancel.is_set():raise InterruptedError('Cancelled before embedding reads')
            values=self.store.decode_rows('embed.weight',ids).values
            h=array('f')
            for token in range(len(ids)):
                row=values[token*self.dimension:(token+1)*self.dimension]
                for stream in range(4):h.extend(row)
            return h

    def from_token_ids(self,ids,cancel=None):
        with self.lock:
            h=self.initial_state(ids,cancel)
            return self.process(h,len(ids),cancel=cancel)

    def apply_residual(self,result,branch,residual):
        with self.lock:
            self._open()
            if not isinstance(result,AttentionLatentResult) or result.owner is not self.owner:raise ValueError('Foreign attention-latent state')
            return self.query.apply_residual(result.query_state,branch,residual)
    def allocated_bytes(self):
        with self.lock:
            self._open();return sum(c.allocated_bytes() for c in (self.query,self.kv_projection,self.kv_norm,self.math))
    def close(self):
        if not hasattr(self,'lock'):return
        with self.lock:
            self.closed=True;errors=[]
            for component in (self.math,self.kv_norm,self.kv_projection,self.query):
                if component is not None:
                    try:component.close()
                    except Exception as error:errors.append(error)
            if errors:raise RuntimeError('Attention-latent cleanup failed: '+str(errors[0]))
    def __enter__(self):self._open();return self
    def __exit__(self,*args):self.close()
    def __del__(self):
        try:self.close()
        except Exception:pass
