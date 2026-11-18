"""Tiny owned BF16 router workload, including a non-warp-aligned row width."""
from array import array
from faie_router import BFloatRouter,select_routes
with BFloatRouter(7,33,3) as op:
    op.upload(b'\x80\x3f'*(7*33),(7,33))
    result=op.run(array('f',[1])*99,3)
    assert result==array('f',[33])*21
    assert select_routes(result,array('f',[0])*7,7,6).indices==((0,1,2,3,4,5),)*3
print('FAIE_ROUTER_SANITIZER_SMOKE_OK')
