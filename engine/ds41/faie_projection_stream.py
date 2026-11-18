"""FAIE bounded row-streamed projection for matrices larger than one workspace.

No whole matrix expansion/residency. Python standard library + own FAIE components.
This trades repeated weight I/O for bounded working buffers, not a speed claim.
"""
from array import array
from pathlib import Path
import threading
from faie_projection import Projection


class StreamedProjection:
    def __init__(self,store,name,max_vectors=1,device=1,chunk_rows=4096,quantization=None,dll=None):
        if type(max_vectors)is not int or not 1<=max_vectors<=8:raise ValueError('Invalid vector capacity')
        if type(chunk_rows)is not int or not 1<=chunk_rows<=65536:raise ValueError('Invalid chunk row limit')
        self.store=store;self.name=name;self.max_vectors=max_vectors;self.quantization=quantization
        self.lock=threading.RLock();self.operation=None;self.closed=False;self.last_chunks=0
        info=store.info(name)
        if len(info.shape)!=2:raise ValueError('Streamed projection needs a matrix')
        if info.dtype=='F8_E4M3' and quantization is None:fmt=0
        elif info.dtype=='I8' and quantization=='fp4-e2m1':fmt=1
        else:raise ValueError('Unsupported explicit projection storage')
        self.rows=info.shape[0];self.columns=info.shape[1]*(2 if fmt else 1)
        if self.rows<1 or not 0<self.columns<=65536 or self.columns%32:raise ValueError('Unsupported projection dimensions')
        input_bytes=4*max_vectors*self.columns
        per_device_row=self.columns+(self.columns+31)//32+4*max_vectors
        self.chunk_rows=min(chunk_rows,self.rows,65536,store.limits.row_count,
                            store.limits.read_bytes//info.shape[1],
                            (8*1024*1024)//self.columns,
                            (16*1024*1024-input_bytes)//per_device_row)
        if self.chunk_rows<1:raise ValueError('A weight row cannot fit configured budgets')
        self.operation=Projection(self.chunk_rows,self.columns,max_vectors,device=device,dll=dll)

    def _open(self):
        if self.closed:raise RuntimeError('Streamed projection is closed')

    def run(self,inputs,vectors=1,cancel=None):
        with self.lock:
            self._open();self.last_chunks=0
            if type(vectors)is not int or not 1<=vectors<=self.max_vectors:raise ValueError('Invalid vector count')
            if not isinstance(inputs,array) or inputs.typecode!='f' or inputs.itemsize!=4:raise TypeError('Expected float32 input array')
            if len(inputs)!=vectors*self.columns:raise ValueError('Input width mismatch')
            if vectors*self.rows*4>self.store.limits.output_bytes:raise ValueError('Assembled output exceeds byte budget')
            if cancel is not None and not isinstance(cancel,threading.Event):raise TypeError('Cancellation needs an Event')
            if cancel is not None and cancel.is_set():raise InterruptedError('Projection cancelled before weight reads')
            result=array('f',[0])*(vectors*self.rows)
            for start in range(0,self.rows,self.chunk_rows):
                if cancel is not None and cancel.is_set():raise InterruptedError('Projection cancelled between chunks')
                stop=min(self.rows,start+self.chunk_rows);rows=stop-start
                self.operation.load_rows(self.store,self.name,range(start,stop),quantization=self.quantization)
                block=self.operation.run(inputs,vectors)
                if cancel is not None and cancel.is_set():raise InterruptedError('Projection cancelled after current chunk')
                for vector in range(vectors):
                    result[vector*self.rows+start:vector*self.rows+stop]=block[vector*rows:(vector+1)*rows]
                self.last_chunks+=1
            return result

    def allocated_bytes(self):
        with self.lock:self._open();return self.operation.allocated_bytes()
    def close(self):
        if not hasattr(self,'lock'):return
        with self.lock:
            self.closed=True
            if self.operation is not None:self.operation.close()
    def __enter__(self):self._open();return self
    def __exit__(self,*args):self.close()
    def __del__(self):
        try:self.close()
        except Exception:pass
