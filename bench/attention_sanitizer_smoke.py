"""Small owned CUDA workload; no model or production service access."""
from array import array
from faie_attention import AttentionOps

with AttentionOps(129,4,64) as op:
    op.upload_sink(array('f',[0])*4)
    op.configure_rope(32,10000.)
    q=array('f',[0])*(129*4*64)
    kv=array('f',[1])*(129*64)
    rotated=op.rotate(q,array('q',range(129)))
    quantized=op.quantize_kv(kv,129)
    assert quantized==kv
    result=op.attend(rotated,quantized,129,128)
    assert abs(result[0]-.5)<1e-6
    assert abs(result[-1]-128/129)<1e-6
    print('FAIE_SANITIZER_SMOKE_OK',op.allocated_bytes())
