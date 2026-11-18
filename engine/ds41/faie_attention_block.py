"""Original FAIE uncompressed attention sub-block, including output/residual.

No FFN/MoE, Engram, KV cache, generated tokens or server integration. Own FAIE
components + Python standard library; CUDA/MSVC are platform dependencies.
"""
from array import array
from dataclasses import dataclass
import json
from pathlib import Path
import threading
from faie_attention_latent import AttentionLatent
from faie_projection import Projection
from faie_projection_stream import StreamedProjection


class GroupedOutputProjection:
    def __init__(self,store,name,groups,rank,columns,max_vectors=1,device=1,dll=None):
        self.store=store;self.name=name;self.groups=groups;self.rank=rank;self.columns=columns
        self.max_vectors=max_vectors;self.lock=threading.RLock();self.operation=None;self.closed=False
        info=store.info(name)
        if info.dtype!='F8_E4M3' or info.shape!=(groups*rank,columns):raise ValueError('Unsupported grouped output matrix')
        if any(type(v)is not int or v<1 for v in (groups,rank,columns)):raise ValueError('Invalid grouped shape')
        self.operation=Projection(rank,columns,max_vectors,device=device,dll=dll)
        self.scale_name=name[:-len('weight')]+'scale'

    def _bf16_weight_cast_is_exact(self,start,stop):
        if self.scale_name not in self.store.mapping:return
        info=self.store.info(self.scale_name);matrix=self.store.info(self.name)
        if info.dtype!='F8_E8M0':raise ValueError('Expected E8M0 grouped scales')
        groups=(self.columns+31)//32
        if info.shape==(matrix.shape[0],groups):ids=range(start,stop)
        elif info.shape==((matrix.shape[0]+31)//32,groups):ids=range(start//32,(stop-1)//32+1)
        else:raise ValueError('Grouped scales do not match matrix')
        raw=self.store.read_rows(self.scale_name,ids).raw
        # E4M3's smallest finite nonzero magnitude is2^-9, largest<2^9.
        # Scale exponents[-124,119] keep every finite product exactly BF16-valued,
        # including its subnormals. Outside this conservative proof, fail closed.
        if not raw or min(raw)<3 or max(raw)>246:
            raise NotImplementedError('Grouped BF16 weight cast needs a nontrivial conversion for these scales')

    def run(self,inputs,vectors=1,cancel=None):
        with self.lock:
            if self.closed:raise RuntimeError('Grouped projection is closed')
            if type(vectors)is not int or not 1<=vectors<=self.max_vectors:raise ValueError('Invalid vector count')
            if not isinstance(inputs,array) or inputs.typecode!='f' or inputs.itemsize!=4:raise TypeError('Expected float32 array')
            if len(inputs)!=vectors*self.groups*self.columns:raise ValueError('Grouped input shape mismatch')
            if vectors*self.groups*self.rank*4>self.store.limits.output_bytes:raise ValueError('Grouped output exceeds byte budget')
            result=array('f',[0])*(vectors*self.groups*self.rank)
            for group in range(self.groups):
                if cancel is not None and cancel.is_set():raise InterruptedError('Grouped output cancelled')
                start=group*self.rank;stop=start+self.rank
                self._bf16_weight_cast_is_exact(start,stop)
                self.operation.load_rows(self.store,self.name,range(start,stop))
                selected=array('f')
                for vector in range(vectors):
                    offset=(vector*self.groups+group)*self.columns
                    selected.extend(inputs[offset:offset+self.columns])
                block=self.operation.run(selected,vectors)
                for vector in range(vectors):
                    offset=(vector*self.groups+group)*self.rank
                    result[offset:offset+self.rank]=block[vector*self.rank:(vector+1)*self.rank]
            return result
    def allocated_bytes(self):
        with self.lock:
            if self.closed:raise RuntimeError('Grouped projection is closed')
            return self.operation.allocated_bytes()
    def close(self):
        if not hasattr(self,'lock'):return
        with self.lock:
            self.closed=True
            if self.operation is not None:self.operation.close()
    def __del__(self):
        try:self.close()
        except Exception:pass


@dataclass(frozen=True)
class AttentionBlockResult:
    shape:tuple
    h:object
    branch:object
    pre_for_ffn:object


class AttentionBlock:
    def __init__(self,checkpoint,layer=0,capacity=1,device=1,dll_directory=None):
        self.lock=threading.RLock();self.closed=False;self.latent=None;self.grouped=None;self.output=None
        root=Path(checkpoint);cfg=json.loads((root/'config.json').read_text(encoding='utf8'))['text_config']
        self.dimension=cfg['hidden_size'];self.capacity=capacity;self.groups=cfg['o_groups'];self.rank=cfg['o_lora_rank']
        width=cfg['num_attention_heads']*cfg['head_dim']
        if width%self.groups:raise ValueError('Output groups do not divide head width')
        directory=Path(dll_directory or Path(__file__).parent)
        try:
            self.latent=AttentionLatent(root,layer,capacity,device,directory)
            prefix=f'layers.{layer}.attn.';store=self.latent.store
            self.grouped=GroupedOutputProjection(store,prefix+'wo_a.weight',self.groups,self.rank,width//self.groups,capacity,device,directory/'faie_projection.dll')
            self.output=StreamedProjection(store,prefix+'wo_b.weight',capacity,device,chunk_rows=4096,dll=directory/'faie_projection.dll')
            if self.output.rows!=self.dimension or self.output.columns!=self.groups*self.rank:raise ValueError('Attention output shape mismatch')
        except Exception:
            self.close();raise
    def _open(self):
        if self.closed:raise RuntimeError('Attention block is closed')
    def process(self,h,tokens=1,carried_pre=None,cancel=None):
        with self.lock:
            self._open();state=self.latent.process(h,tokens,carried_pre,cancel)
            grouped=self.grouped.run(state.latent,tokens,cancel)
            branch=self.output.run(grouped,tokens,cancel)
            if cancel is not None and cancel.is_set():raise InterruptedError('Attention block cancelled before residual')
            merged=self.latent.apply_residual(state,branch,h)
            current_pre=state.query_state.stage_state.hc_state.pre
            return AttentionBlockResult((tokens,4,self.dimension),merged,branch,current_pre)
    def from_token_ids(self,ids,cancel=None):
        with self.lock:
            self._open();h=self.latent.initial_state(ids,cancel)
            return self.process(h,len(ids),cancel=cancel)
    def allocated_bytes(self):
        with self.lock:
            self._open();return sum(c.allocated_bytes() for c in (self.latent,self.grouped,self.output))
    def close(self):
        if not hasattr(self,'lock'):return
        with self.lock:
            self.closed=True;errors=[]
            for component in (self.output,self.grouped,self.latent):
                if component is not None:
                    try:component.close()
                    except Exception as error:errors.append(error)
            if errors:raise RuntimeError('Attention block cleanup failed: '+str(errors[0]))
    def __enter__(self):self._open();return self
    def __exit__(self,*args):self.close()
    def __del__(self):
        try:self.close()
        except Exception:pass
