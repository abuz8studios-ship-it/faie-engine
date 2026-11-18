"""Predeclared equal-budget retention tradeoff, no model/geometry claims."""
import argparse,ctypes,hashlib,json,random,statistics,sys,time
from pathlib import Path

class _Counters(ctypes.Structure):
    _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in ['peak','working','paged_peak','paged','nonpaged_peak','nonpaged','pagefile','pagefile_peak','private']]
if sys.platform=='win32':
    _kernel=ctypes.WinDLL('kernel32');_kernel.GetCurrentProcess.restype=ctypes.c_void_p
    _memory_api=ctypes.WinDLL('psapi').GetProcessMemoryInfo
    _memory_api.argtypes=[ctypes.c_void_p,ctypes.POINTER(_Counters),ctypes.c_ulong];_memory_api.restype=ctypes.c_int

def working_set():
    if sys.platform!='win32':return None
    counter=_Counters();counter.cb=ctypes.sizeof(counter)
    if not _memory_api(_kernel.GetCurrentProcess(),ctypes.byref(counter),counter.cb):return None
    return {'working_set_bytes':counter.working,'private_bytes':counter.private}

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--protocol',type=Path);a=p.parse_args()
    here=Path(__file__).resolve();modules=here.parent
    if not (modules/'faie_memory_arena.py').exists():modules=modules.parent/'engine/ds41'
    sys.path.insert(0,str(modules));from faie_memory_arena import MemoryArena,MemoryKey
    protocol=a.protocol or here.with_name('memory_retention_protocol.json');cfg=json.loads(protocol.read_text(encoding='utf8'))
    params={k:cfg[k] for k in ['capacity','key_bytes','value_bytes','confirmation_threshold','protected_fraction','lease_ticks']}
    report={'module_sha256':hashlib.sha256((modules/'faie_memory_arena.py').read_bytes()).hexdigest(),
      'protocol_sha256':hashlib.sha256(protocol.read_bytes()).hexdigest(),'bench_sha256':hashlib.sha256(here.read_bytes()).hexdigest(),
      'purpose':cfg['purpose'],'promotion':'No production or learned-memory promotion','cases':[],'all_pass':False,
      'process_memory_before':working_set(),'timing_note':'Single-process CPU observations; not isolated rigorous speed/energy comparisons or process memory plateau proof'}
    with a.out.open('x',encoding='utf8') as output:
        try:
            for seed in cfg['seeds']:
                rng=random.Random(seed);old_ids=rng.sample(range(100000),16);scan_ids=rng.sample(range(100000,200000),1024)
                keys=lambda i:MemoryKey('exact-fact',surface=str(i))
                pairs={}
                for policy in ['lru','consolidated']:
                    arena=MemoryArena(policy=policy,**params);budget=arena.buffer_bytes();ids_before={id(arena._arena),id(arena._index),id(arena._index_scratch),id(arena._scratch)}
                    latencies=[]
                    def put(i,value):
                        start=time.perf_counter_ns();arena.put(keys(i),value);latencies.append(time.perf_counter_ns()-start)
                    for repeat in range(3):
                        for i in old_ids:put(i,('old:'+str(i)).encode())
                    for i in scan_ids[:256]:put(i,('new:'+str(i)).encode())
                    old=sum(arena.get(keys(i),False) is not None for i in old_ids)
                    recent=sum(arena.get(keys(i),False) is not None for i in scan_ids[192:256])
                    unknown=sum(arena.get(keys(i),False) is not None for i in range(300000,300016))
                    assert unknown==0 and old+recent==64
                    queries=[]
                    for i in old_ids+scan_ids[192:256]:
                        start=time.perf_counter_ns();arena.get(keys(i),False);queries.append(time.perf_counter_ns()-start)
                    pair={'seed':seed,'policy':policy,'explicit_buffer_bytes':budget,'old_recall':old/16,'recent_recall':recent/64,
                          'all_queried_record_recall':(old+recent)/80,'weighted_recall':(4*old+recent)/128,
                          'unknown_false_associations':unknown,'put_p50_ns':statistics.median(latencies),
                          'put_p95_ns':sorted(latencies)[int(.95*(len(latencies)-1))],
                          'peek_p50_ns':statistics.median(queries),'peek_p95_ns':sorted(queries)[int(.95*(len(queries)-1))]}
                    # Rebuild equal-budget arenas; known-old facts are still present
                    # when corrected. A correction is not another confirmation.
                    corrected=MemoryArena(policy=policy,**params)
                    for repeat in range(3):
                        for i in old_ids:corrected.put(keys(i),b'old')
                    for i in old_ids:
                        corrected.put(keys(i),b'corrected');entry=corrected.get(keys(i),False)
                        assert entry.value==b'corrected' and entry.revision==2 and not entry.protected
                    pair['immediate_correction_accuracy']=1.
                    for i in scan_ids[:64]:corrected.put(keys(i),b'new')
                    assert all(corrected.get(keys(i),False) is None for i in old_ids)
                    pair['correction_resets_protection']=True
                    for i in scan_ids[256:]:put(i,('new:'+str(i)).encode())
                    assert all(arena.get(keys(i),False) is None for i in old_ids)
                    assert all(arena.get(keys(i),False) is not None for i in scan_ids[-64:])
                    assert arena.buffer_bytes()==budget and corrected.buffer_bytes()==budget
                    assert {id(arena._arena),id(arena._index),id(arena._index_scratch),id(arena._scratch)}==ids_before
                    assert not hasattr(arena,'__dict__')
                    pair['lease_expired_old_recall']=0.;pair['post_expiry_recent_recall']=1.;pair['fixed_buffers']=True
                    report['cases'].append(pair);pairs[policy]=pair
                assert pairs['lru']['explicit_buffer_bytes']==pairs['consolidated']['explicit_buffer_bytes']
            report['all_pass']=True;report['process_memory_after']=working_set()
        except Exception as error:report['error']=type(error).__name__+': '+str(error);raise
        finally:json.dump(report,output,indent=2);output.flush()
    print(json.dumps({'workload_pairs':len(report['cases'])//2,'all_pass':report['all_pass'],'bytes_each':report['cases'][0]['explicit_buffer_bytes'],
      'recall':{p:{k:report['cases'][i][k] for k in ['old_recall','recent_recall','all_queried_record_recall','weighted_recall']} for i,p in enumerate(['lru','consolidated'])}}))
if __name__=='__main__':main()
