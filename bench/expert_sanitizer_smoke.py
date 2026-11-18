"""Owned tiny expert workload including a partial final CUDA block."""
from array import array
import math
from faie_expert_ops import ExpertActivation,ExpertDown
with ExpertActivation(73,3) as op:
    result=op.process(array('f',[1])*219,array('f',[1])*219,3,array('f',[0,.5,1]))
    assert all(x==0 for x in result[:73])
    assert all(abs(x-.5/(1+math.exp(-1)))<.002 for x in result[73:146])
    assert all(abs(x-1/(1+math.exp(-1)))<.004 for x in result[146:])
    assert op.allocated_bytes()==1764
with ExpertDown(5,64,3) as op:
    op.upload(bytes([0x38])*320,(5,64),0)
    assert op.run(array('f',[1])*192,3)==array('f',[64])*15
print('FAIE_EXPERT_SANITIZER_SMOKE_OK')
