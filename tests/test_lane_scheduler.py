import concurrent.futures, sys, threading, time, unittest
from types import SimpleNamespace
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'serve'))
from faie2_lanes_worker import LaneEngine, LaneBusy, Job

EOS=99999
class Fake:
    def __init__(self):
        self.active=1; self.state=[None]*8; self.fail=False
    def lanes_set_active(self,n): self.active=n
    def lane_reset(self,l): self.state[l]=dict(p=[],n=0,base=0,early=False)
    def lanes_forward(self,blocks):
        if self.fail: self.fail=False; raise RuntimeError('prefill fault')
        for l,b in enumerate(blocks): self.state[l]['p']+=b
    def lanes_spec_begin(self,anchors):
        for l in range(self.active):
            s=self.state[l];s['base']=sum(s['p'])+anchors[l];s['early']=anchors[l]==99
    def lane_npast(self,l): return len(self.state[l]['p'])+self.state[l]['n']
    def lane_copy(self,src,dst): self.state[dst]=dict(self.state[src])
    def lanes_spec_step(self):
        time.sleep(.002)
        out=[]
        for l in range(self.active):
            s=self.state[l]; n=s['n']; out.append([EOS] if s['early'] and n>=2 else [s['base']+n,s['base']+n+1]);s['n']+=2
        return out

def make(**kw):
    fake=Fake();return LaneEngine(SimpleNamespace(eng=fake,ctx=512),8,EOS,wait_ms=20,**kw),fake

class Gates(unittest.TestCase):
    def test_distinct_prompts_mixed_limits_eos_and_compaction(self):
        eng,_=make();barrier=threading.Barrier(8)
        def one(i):
            p=[1,i,99 if i==3 else 7];n=3+i
            barrier.wait();out,finish,stats=eng.generate(p,n,[],lambda ids:False)
            expected=[sum(p)+j for j in range(2 if i==3 else n)]
            self.assertEqual(out,expected);self.assertEqual(stats['cached_n'],0)
            self.assertEqual(stats['batch_size'],8);self.assertEqual(finish,'stop' if i==3 else 'length')
        with concurrent.futures.ThreadPoolExecutor(8) as pool:list(pool.map(one,range(8)))
    def test_callback_cancel_does_not_contaminate_next_request(self):
        eng,_=make();a=eng.generate([1,2],100,[],lambda ids:True)
        self.assertEqual(a[1],'stop');self.assertEqual(len(a[0]),2)
        self.assertEqual(eng.generate([3,4],5,[],lambda ids:False)[0],[7,8,9,10,11])
    def test_callback_exception_drains_and_recovery(self):
        eng,_=make()
        def broken(ids):raise BrokenPipeError('disconnected')
        with self.assertRaises(BrokenPipeError):eng.generate([1],100,[],broken)
        self.assertEqual(eng.generate([2],3,[],lambda ids:False)[0],[2,3,4])
    def test_native_failure_recovery(self):
        eng,fake=make();fake.fail=True
        with self.assertRaisesRegex(RuntimeError,'prefill fault'):eng.generate([1,2],8,[],lambda ids:False)
        self.assertEqual(eng.generate([3,4],4,[],lambda ids:False)[0],[7,8,9,10])
    def test_expired_job_rejected_before_native_use(self):
        eng,_=make(queue_timeout=.01);job=Job([1],4,submitted=time.perf_counter()-1)
        eng.pending.put(job);self.assertTrue(job.done.wait(2));self.assertIsInstance(job.error,LaneBusy)
    def test_invalid_or_image_requests_rejected(self):
        eng,_=make()
        with self.assertRaises(ValueError):eng.generate([],3,[],lambda ids:False)
        with self.assertRaises(ValueError):eng.generate([1],3,[],lambda ids:False,pictures=('rows','desc'))
        with self.assertRaises(ValueError):eng.generate([-1],3,[],lambda ids:False)
        with self.assertRaises(ValueError):eng.generate([True],3,[],lambda ids:False)
    def test_slow_consumer_is_cancelled_and_worker_recovers(self):
        eng,_=make()
        def slow(ids):time.sleep(.05);return False
        with self.assertRaises(LaneBusy):eng.generate([1],128,[],slow)
        self.assertEqual(eng.generate([2],3,[],lambda ids:False)[0],[2,3,4])
    def test_bounded_admission_rejects_overflow(self):
        eng,fake=make(queue_limit=1);entered=threading.Event();release=threading.Event()
        step=fake.lanes_spec_step
        def held():entered.set();release.wait(2);return step()
        fake.lanes_spec_step=held
        eng.pending.put(Job([1],2));self.assertTrue(entered.wait(2))
        eng.pending.put(Job([2],2))
        try:
            with self.assertRaises(LaneBusy):eng.generate([3],2,[],lambda ids:False)
        finally:release.set()

if __name__=='__main__':unittest.main(verbosity=2)
