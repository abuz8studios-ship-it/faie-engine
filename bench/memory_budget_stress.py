"""Bounded-state stress at fixed capacity; no claim of arbitrary-run proof."""
import argparse,gc,hashlib,json,sys,time,tracemalloc
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    gate=Path(__file__).resolve();modules=gate.parent
    if not (modules/'faie_memory_arena.py').exists():modules=modules.parent/'engine/ds41'
    sys.path.insert(0,str(modules));from faie_memory_arena import MemoryArena,MemoryKey
    sys.path.insert(0,str(gate.parent));from memory_retention_bench import working_set
    report={'module_sha256':hashlib.sha256((modules/'faie_memory_arena.py').read_bytes()).hexdigest(),
      'gate_sha256':hashlib.sha256(gate.read_bytes()).hexdigest(),'cases':[],'all_pass':False,
      'acceptance':{'updates_after_warmup_per_policy':50000,'explicit_buffers_must_remain_identical':True,'tracemalloc_retained_growth_max_bytes':65536,'private_growth_max_bytes_when_available':16777216},
      'scope':'One bounded pure-CPU workload per policy, not complete inference or unlimited-duration process-memory proof'}
    with a.out.open('x',encoding='utf8') as output:
        try:
            for policy in ['lru','consolidated']:
                memory=MemoryArena(64,128,128,policy=policy,lease_ticks=512)
                def update(i):
                    key=MemoryKey('stress',root='علم',pattern='فِعْل',sense='exact-test',surface=str(i))
                    memory.put(key,str(i).encode())
                    if i%7==0:memory.put(key,str(i).encode());memory.put(key,str(i).encode())
                    if i%11==0:assert memory.get(key).value==str(i).encode()
                for i in range(1000):update(i)
                budget=memory.buffer_bytes();buffers={id(memory._arena),id(memory._scratch),id(memory._index),id(memory._index_scratch)}
                gc.collect();tracemalloc.start();before=tracemalloc.get_traced_memory()[0];process_before=working_set();samples=[]
                started=time.perf_counter()
                for i in range(1000,51000):
                    update(i)
                    if i in (1999,10999,50999):
                        gc.collect();current,peak=tracemalloc.get_traced_memory()
                        assert memory.buffer_bytes()==budget and memory.stats()['entries']==64
                        assert {id(memory._arena),id(memory._scratch),id(memory._index),id(memory._index_scratch)}==buffers
                        samples.append({'updates':i-999,'traced_current_bytes':current,'traced_peak_bytes':peak,'process':working_set()})
                gc.collect();current,peak=tracemalloc.get_traced_memory();process_after=working_set();tracemalloc.stop()
                growth=current-before;assert growth<=65536,growth
                private_growth=None
                if process_before is not None and process_after is not None:
                    private_growth=process_after['private_bytes']-process_before['private_bytes'];assert private_growth<=16777216,private_growth
                # Most recent record correct, and old exact data cannot be found
                # by asking for a different unseen key.
                assert memory.get(MemoryKey('stress',root='علم',pattern='فِعْل',sense='exact-test',surface='50999'),False).value==b'50999'
                assert memory.get(MemoryKey('stress',root='علم',pattern='فِعْل',sense='unseen',surface='50999'),False) is None
                report['cases'].append({'policy':policy,'pass':True,'updates_after_warmup':50000,'explicit_buffer_bytes':budget,
                  'traced_retained_growth_bytes':growth,'private_growth_bytes':private_growth,'samples':samples,
                  'wall_seconds_with_tracing':time.perf_counter()-started,'timing_is_not_a_production_benchmark':True})
            report['all_pass']=True
        except Exception as error:report['error']=type(error).__name__+': '+str(error);raise
        finally:
            if tracemalloc.is_tracing():tracemalloc.stop()
            json.dump(report,output,indent=2);output.flush()
    print(json.dumps({'all_pass':report['all_pass'],'cases':[{k:c[k] for k in ['policy','updates_after_warmup','traced_retained_growth_bytes','private_growth_bytes']} for c in report['cases']]}))
if __name__=='__main__':main()
