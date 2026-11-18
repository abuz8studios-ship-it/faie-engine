"""Bounded text-only microbatching; one worker owns all native engine operations."""
import contextlib
from dataclasses import dataclass, field
import queue
import threading
import time


class LaneBusy(RuntimeError):
    pass


class LaneInvalid(ValueError):
    pass


@dataclass
class Job:
    prompt: list
    limit: int
    submitted: float = field(default_factory=time.perf_counter)
    tokens: queue.Queue = field(default_factory=lambda: queue.Queue(maxsize=32))
    cancel: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    stats: dict = field(default_factory=dict)
    finish: str = 'length'
    error: Exception = None
    emitted: int = 0


class LaneEngine:
    def __init__(self, raw, lanes, eos, wait_ms=5, queue_limit=64, queue_timeout=60):
        self.raw, self.lanes, self.eos = raw, lanes, eos
        self.wait_s, self.queue_timeout = wait_ms/1000, queue_timeout
        self.pending = queue.Queue(maxsize=queue_limit)
        # Existing handlers can enter this concurrently; the worker is the CUDA owner.
        self.lock = contextlib.nullcontext()
        self.nsnap, self.park_limit, self.parks = 0, 0, {}
        self.worker = threading.Thread(target=self._run, name='faie2-lanes', daemon=True)
        self.worker.start()

    def __getattr__(self, name):
        return getattr(self.raw, name)

    def generate(self, prompt, max_new, marks, on_tokens, pictures=None):
        if pictures:
            raise LaneInvalid('Lane mode is text-only; use the single-stream server for images')
        if not prompt or max_new < 1 or len(prompt)+8 >= self.ctx:
            raise LaneInvalid('Invalid lane prompt or output limit')
        if any(not isinstance(t,int) or isinstance(t,bool) or not 0 <= t < 248320 for t in prompt):
            raise LaneInvalid('Lane token IDs must be integers in the model vocabulary')
        job = Job(list(prompt), max_new)
        try:
            self.pending.put_nowait(job)
        except queue.Full:
            raise LaneBusy('The lane request queue is full; retry later') from None
        out = []
        try:
            while True:
                try:
                    ids = job.tokens.get(timeout=.1)
                except queue.Empty:
                    if job.done.is_set():
                        break
                    if not self.worker.is_alive():
                        raise RuntimeError('Lane worker stopped')
                    continue
                out.extend(ids)
                if on_tokens(ids):
                    job.cancel.set()
                    if not job.done.wait(10):
                        raise RuntimeError('Lane cancellation did not drain')
                    job.finish = 'stop'
                    break
            if job.error:
                raise job.error
            stats = dict(job.stats)
            stats['predicted_n'] = len(out)
            stats['predicted_per_second'] = round(len(out)/max(stats.get('predicted_ms',0)/1000,1e-9),1)
            return out, job.finish, stats
        finally:
            job.cancel.set()

    def _finish(self, job, start, pre_end, batch_size, error=None):
        end = time.perf_counter()
        job.error = error
        job.stats = dict(prompt_n=len(job.prompt), cached_n=0, prefilled_n=len(job.prompt)-1,
                         cache_source='fresh-lanes', queue_ms=round((start-job.submitted)*1000,1),
                         batch_started_monotonic=start, decode_started_monotonic=pre_end,
                         prompt_ms=round((pre_end-start)*1000,1),
                         predicted_ms=round((end-pre_end)*1000,1), batch_size=batch_size)
        job.done.set()

    def _run(self):
        while True:
            first = self.pending.get()
            jobs = [first]
            deadline = time.perf_counter()+self.wait_s
            while len(jobs) < self.lanes:
                try:
                    jobs.append(self.pending.get(timeout=max(0,deadline-time.perf_counter())))
                except queue.Empty:
                    break
            now = time.perf_counter()
            active = []
            for job in jobs:
                if job.cancel.is_set() or now-job.submitted > self.queue_timeout:
                    self._finish(job,now,now,0,LaneBusy('Request expired before GPU admission'))
                else:
                    active.append(job)
            if not active:
                continue
            try:
                self._batch(active)
            except Exception as error:
                # Each subsequent batch starts with a complete per-lane recurrent reset.
                for job in active:
                    if not job.done.is_set():
                        self._finish(job,now,time.perf_counter(),len(active),error)

    def _batch(self, jobs):
        eng, count = self.raw.eng, len(jobs)
        start = time.perf_counter()
        eng.lanes_set_active(count)
        for lane in range(count):
            eng.lane_reset(lane)
        pre = [j.prompt[:-1] for j in jobs]
        for offset in range(0,max(map(len,pre)),8):
            eng.lanes_forward([p[offset:offset+8] for p in pre])
        eng.lanes_spec_begin([j.prompt[-1] for j in jobs]+[0]*(self.lanes-count))
        pre_end = time.perf_counter()
        slots = list(jobs)
        while slots:
            # Remove cancellations and full-context lanes before the native stage checks bounds.
            for lane in reversed(range(len(slots))):
                job = slots[lane]
                if job.cancel.is_set() or eng.lane_npast(lane)+8 > self.ctx:
                    job.finish = 'stop' if job.cancel.is_set() else 'length'
                    self._finish(job,start,pre_end,count)
                    last = len(slots)-1
                    if lane != last:
                        eng.lane_copy(last,lane)
                        slots[lane] = slots[last]
                    slots.pop()
            if not slots:
                break
            eng.lanes_set_active(len(slots))
            emits = eng.lanes_spec_step()
            finished = []
            for lane,job in enumerate(slots):
                emit = emits[lane]
                stop = next((i for i,t in enumerate(emit) if t==self.eos),None)
                new = (emit if stop is None else emit[:stop])[:job.limit-job.emitted]
                job.emitted += len(new)
                if new:
                    try:
                        job.tokens.put_nowait(new)
                    except queue.Full:
                        job.cancel.set()
                        job.error = LaneBusy('Consumer is too slow; lane cancelled')
                if stop is not None or job.emitted >= job.limit or job.cancel.is_set():
                    job.finish = 'stop' if stop is not None or job.cancel.is_set() else 'length'
                    finished.append(lane)
            for lane in reversed(finished):
                job = slots[lane]
                self._finish(job,start,pre_end,count,job.error)
                last = len(slots)-1
                if lane != last:
                    eng.lane_copy(last,lane)
                    slots[lane] = slots[last]
                slots.pop()
