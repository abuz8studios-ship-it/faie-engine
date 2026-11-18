"""Original FAIE HC/query-input stage plus bounded Wq_b head expansion.

Outputs are before positional encoding or attention. No model server is started.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import threading
from faie_query_stage import QueryStage
from faie_projection_stream import StreamedProjection


@dataclass(frozen=True)
class QueryHeadsResult:
    owner:object
    stage_state:object
    shape:tuple
    queries:object


class QueryHeads:
    def __init__(self,checkpoint,layer=0,capacity=1,device=1,chunk_rows=4096,dll_directory=None):
        self.lock=threading.RLock();self.owner=object();self.stage=None;self.expansion=None;self.closed=False
        root=Path(checkpoint);cfg=json.loads((root/'config.json').read_text(encoding='utf8'))['text_config']
        self.heads=cfg['num_attention_heads'];self.head_dimension=cfg['head_dim']
        directory=Path(dll_directory or Path(__file__).parent)
        try:
            self.stage=QueryStage(root,layer,capacity,device,directory)
            self.expansion=StreamedProjection(self.stage.store,f'layers.{layer}.attn.wq_b.weight',capacity,device,chunk_rows,
                                               dll=directory/'faie_projection.dll')
            if self.expansion.rows!=self.heads*self.head_dimension or self.expansion.columns!=self.stage.query_rank:
                raise ValueError('Query-head matrix does not match model configuration')
        except Exception:
            self.close();raise

    def _open(self):
        if self.closed:raise RuntimeError('Query-head stage is closed')
    def process(self,h,tokens=1,cancel=None,carried_pre=None):
        with self.lock:
            self._open()
            if cancel is not None and cancel.is_set():raise InterruptedError('Query-head stage cancelled')
            state=self.stage.process(h,tokens,carried_pre=carried_pre)
            queries=self.expansion.run(state.normalized,tokens,cancel)
            return QueryHeadsResult(self.owner,state,(tokens,self.heads,self.head_dimension),queries)
    def apply_residual(self,result,branch,residual):
        with self.lock:
            self._open()
            if not isinstance(result,QueryHeadsResult) or result.owner is not self.owner:raise ValueError('Foreign query-head state')
            return self.stage.apply_residual(result.stage_state,branch,residual)
    def allocated_bytes(self):
        with self.lock:
            self._open();return self.stage.allocated_bytes()+self.expansion.allocated_bytes()
    def close(self):
        if not hasattr(self,'lock'):return
        with self.lock:
            self.closed=True;errors=[]
            for component in (self.expansion,self.stage):
                if component is not None:
                    try:component.close()
                    except Exception as error:errors.append(error)
            if errors:raise RuntimeError('Query-head cleanup failed: '+str(errors[0]))
    def __enter__(self):self._open();return self
    def __exit__(self,*args):self.close()
    def __del__(self):
        try:self.close()
        except Exception:pass
