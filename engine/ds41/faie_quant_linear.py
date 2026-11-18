"""FAIE original quantized linear adapter: bounded reusable CUDA workspace.

Runtime dependencies: Python standard library and FAIE's own numeric/linear DLL,
plus CUDA/MSVC platform runtimes. Output is F32 on the host. No model inference,
activation quantization, BF16 output rounding or bias is implicitly applied.
"""
from array import array
from pathlib import Path
import ctypes
import os
import threading


class QuantizedLinear:
    def __init__(self,max_rows,max_columns,max_vectors=1,device=1,dll=None):
        for value,limit in [(max_rows,65536),(max_columns,65536),(max_vectors,8)]:
            if type(value)is not int or not 1<=value<=limit:raise ValueError('Invalid workspace capacity')
        count=max_rows*max_columns
        allocated=count+max_rows*((max_columns+31)//32)+4*max_vectors*(max_columns+max_rows)
        if count>8*1024*1024 or allocated>16*1024*1024:raise ValueError('Workspace exceeds byte budget')
        self.lock=threading.RLock();self.handle=ctypes.c_void_p();self.ready=False
        self.capacity=(max_rows,max_columns,max_vectors);self.shape=None;self.dll_handles=[]
        cuda=os.environ.get('CUDA_PATH')
        if cuda and hasattr(os,'add_dll_directory'):
            for directory in (Path(cuda)/'bin',Path(cuda)/'bin/x64'):
                if directory.is_dir():self.dll_handles.append(os.add_dll_directory(str(directory)))
        self.library=ctypes.CDLL(str(Path(dll or Path(__file__).with_name('faie_quant_linear.dll')).resolve()))
        self.create=self.library.faie_linear_create
        self.create.argtypes=[*[ctypes.c_int]*4,ctypes.POINTER(ctypes.c_void_p)];self.create.restype=ctypes.c_int
        self.upload_fn=self.library.faie_linear_upload
        self.upload_fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,*[ctypes.c_int]*5]
        self.upload_fn.restype=ctypes.c_int
        self.run_fn=self.library.faie_linear_run
        self.run_fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int]
        self.run_fn.restype=ctypes.c_int
        self.bytes_fn=self.library.faie_linear_bytes
        self.bytes_fn.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_size_t)];self.bytes_fn.restype=ctypes.c_int
        self.destroy=self.library.faie_linear_destroy
        self.destroy.argtypes=[ctypes.POINTER(ctypes.c_void_p)];self.destroy.restype=ctypes.c_int
        self._check(self.create(device,max_rows,max_columns,max_vectors,ctypes.byref(self.handle)))

    @staticmethod
    def _check(code):
        if code:raise RuntimeError('FAIE linear operation failed: '+str(code))

    def _open(self):
        if not self.handle.value:raise RuntimeError('FAIE linear workspace is closed')

    def upload(self,raw,shape,fmt,scales=None,scale_rows=1):
        with self.lock:
            self._open();self.ready=False;self.shape=None
            if not isinstance(shape,tuple) or len(shape)!=2 or any(type(v)is not int or v<1 for v in shape):
                raise ValueError('Weights need a positive matrix shape')
            rows,columns=shape
            if rows>self.capacity[0] or columns>self.capacity[1]:raise ValueError('Weights exceed workspace capacity')
            if type(fmt)is not int or fmt not in (0,1):raise ValueError('Expected E4M3 or packed E2M1')
            if fmt==1 and columns%2:raise ValueError('Packed E2M1 needs even row width')
            if not isinstance(raw,bytes) or len(raw)!=(rows*columns//2 if fmt else rows*columns):
                raise ValueError('Weight byte count does not match shape')
            if scales is not None:
                if type(scale_rows)is not int or scale_rows not in (1,32):raise ValueError('Invalid scale geometry')
                expected=((rows+scale_rows-1)//scale_rows)*((columns+31)//32)
                if not isinstance(scales,bytes) or len(scales)!=expected:raise ValueError('Scale byte count does not match shape')
            weight_buffer=ctypes.create_string_buffer(raw,len(raw))
            scale_buffer=ctypes.create_string_buffer(scales,len(scales)) if scales is not None else None
            self._check(self.upload_fn(self.handle,weight_buffer,len(raw),scale_buffer,len(scales) if scales is not None else 0,
                                      rows,columns,fmt,scale_rows if scales is not None else 0,32 if scales is not None else 0))
            self.shape=shape;self.ready=True

    def load_rows(self,store,name,row_ids,quantization=None):
        with self.lock:
            self._open();self.ready=False;self.shape=None
            info=store.info(name)
            if len(info.shape)!=2:raise ValueError('Linear weights must be matrices')
            if not isinstance(row_ids,(list,tuple,range)) or not row_ids:raise ValueError('Select a bounded nonempty row sequence')
            if quantization not in (None,'fp4-e2m1'):raise ValueError('Unsupported quantization')
            if info.dtype=='F8_E4M3' and quantization is None:fmt=0
            elif info.dtype=='I8' and quantization=='fp4-e2m1':fmt=1
            else:raise ValueError('Expected E4M3 or explicitly marked packed E2M1 storage')
            columns=info.shape[1]*(2 if fmt else 1)
            if len(row_ids)>self.capacity[0] or columns>self.capacity[1]:raise ValueError('Selected weights exceed workspace capacity')
            data=store.read_rows(name,row_ids)
            scale_name=name[:-len('weight')]+'scale' if name.endswith('weight') else None
            scales=None
            if scale_name in store.mapping:
                sc=store.info(scale_name);groups=(columns+31)//32
                if sc.dtype!='F8_E8M0':raise ValueError('Expected E8M0 weight scales')
                if sc.shape==(info.shape[0],groups):indices=row_ids
                elif fmt==0 and sc.shape==((info.shape[0]+31)//32,groups):indices=[i//32 for i in row_ids]
                else:raise ValueError('Scale shape does not match linear weights')
                scales=store.read_rows(scale_name,indices).raw
            elif fmt:raise ValueError('Packed FP4 model weights require scales')
            self.upload(data.raw,(len(row_ids),columns),fmt,scales,scale_rows=1)
            return {'shape':self.shape,'format':fmt,'selected_rows':tuple(row_ids)}

    def run(self,inputs,vectors=1):
        with self.lock:
            self._open()
            if not self.ready:raise RuntimeError('No verified upload is ready')
            if type(vectors)is not int or not 1<=vectors<=self.capacity[2]:raise ValueError('Invalid vector count')
            if not isinstance(inputs,array) or inputs.typecode!='f' or inputs.itemsize!=4:
                raise TypeError('Inputs must be a float32 array')
            rows,columns=self.shape
            if len(inputs)!=vectors*columns:raise ValueError('Input length does not match uploaded weights')
            source=(ctypes.c_float*len(inputs)).from_buffer(inputs)
            output=array('f',[0.0])*(vectors*rows)
            target=(ctypes.c_float*len(output)).from_buffer(output)
            self._check(self.run_fn(self.handle,source,len(inputs),target,len(output),vectors))
            return output

    def allocated_bytes(self):
        with self.lock:
            self._open();result=ctypes.c_size_t()
            self._check(self.bytes_fn(self.handle,ctypes.byref(result)));return result.value

    def close(self):
        if not hasattr(self,'lock'):return
        with self.lock:
            if self.handle.value:
                code=self.destroy(ctypes.byref(self.handle));self.ready=False;self.shape=None
                self._check(code)

    def __enter__(self):self._open();return self
    def __exit__(self,*args):self.close()
    def __del__(self):
        try:self.close()
        except Exception:pass
