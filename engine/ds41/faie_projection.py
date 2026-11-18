"""Original FAIE activation-quantized, BF16-rounded projection adapter."""
from array import array
from pathlib import Path
import ctypes
from faie_quant_linear import QuantizedLinear


class Projection(QuantizedLinear):
    def __init__(self,*args,dll=None,**kwargs):
        super().__init__(*args,dll=dll or Path(__file__).with_suffix('.dll'),**kwargs)
        self.run_fn=self.library.faie_projection_run
        self.run_fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int]
        self.run_fn.restype=ctypes.c_int
        self.quantize_fn=self.library.faie_activation_quantize
        self.quantize_fn.argtypes=self.run_fn.argtypes;self.quantize_fn.restype=ctypes.c_int
        self.round_fn=self.library.faie_bf16_round
        self.round_fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t]
        self.round_fn.restype=ctypes.c_int

    def run(self,inputs,vectors=1):
        with self.lock:
            self._open()
            if self.ready and self.shape[1]%32:raise ValueError('Projection input width must be divisible by 32')
            return super().run(inputs,vectors)

    def quantize(self,inputs,vectors=1):
        with self.lock:
            self._open()
            if not self.ready:raise RuntimeError('No verified upload is ready')
            if self.shape[1]%32:raise ValueError('Quantized activation width must be divisible by 32')
            if type(vectors)is not int or not 1<=vectors<=self.capacity[2]:raise ValueError('Invalid vector count')
            if not isinstance(inputs,array) or inputs.typecode!='f' or inputs.itemsize!=4:raise TypeError('Expected float32 array')
            if len(inputs)!=vectors*self.shape[1]:raise ValueError('Activation length mismatch')
            result=array('f',[0])*len(inputs)
            source=(ctypes.c_float*len(inputs)).from_buffer(inputs)
            target=(ctypes.c_float*len(result)).from_buffer(result)
            self._check(self.quantize_fn(self.handle,source,len(inputs),target,len(result),vectors))
            return result

    def round_bf16(self,inputs):
        with self.lock:
            self._open()
            if not isinstance(inputs,array) or inputs.typecode!='f' or inputs.itemsize!=4:raise TypeError('Expected float32 array')
            if not 0<len(inputs)<=self.capacity[0]*self.capacity[2]:raise ValueError('Rounding length exceeds workspace')
            result=array('f',[0])*len(inputs)
            source=(ctypes.c_float*len(inputs)).from_buffer(inputs)
            target=(ctypes.c_float*len(result)).from_buffer(result)
            self._check(self.round_fn(self.handle,source,len(inputs),target,len(result)))
            return result
