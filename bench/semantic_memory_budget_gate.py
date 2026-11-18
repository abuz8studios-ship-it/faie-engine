"""Finite online-learning and eviction stress with fixed semantic buffers."""
import argparse,gc,hashlib,json,sys,time,tracemalloc
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    here=Path(__file__).resolve();modules=here.parent
    if not (modules/'faie_semantic_memory.py').exists():modules=modules.parent/'engine/ds41'
    sys.path.insert(0,str(modules));sys.path.insert(0,str(here.parent))
    from faie_semantic_memory import SemanticMemory
    from faie_memory_arena import MemoryKey
    from memory_retention_bench import working_set
    memory=SemanticMemory.load(a.checkpoint);records=[memory._record(i) for i in range(memory.capacity) if memory._record(i) is not None]
    positive=records[0][0];negative=records[1][0]
    def learn(i):return memory.learn('science and learning observation '+str(i),positive,negative)
    for i in range(200):learn(i)
    arrays=[memory._weights,memory._gradient,memory._identities,memory._seen,memory._support,memory._operator_support,
            memory._facts._arena,memory._facts._index,memory._facts._index_scratch,memory._facts._scratch,
            memory._edges._arena,memory._edges._index,memory._edges._index_scratch,memory._edges._scratch]
    identities={id(x) for x in arrays};budget=memory.buffer_bytes();before_hash=hashlib.sha256(memory._weights.tobytes()).hexdigest()
    report={'module_sha256':hashlib.sha256((modules/'faie_semantic_memory.py').read_bytes()).hexdigest(),'gate_sha256':hashlib.sha256(here.read_bytes()).hexdigest(),
      'all_pass':False,'explicit_buffer_bytes':budget,'learning_cycles':5000,'eviction_cycles':2000,
      'acceptance':{'retained_traced_growth_max_bytes':65536,'private_growth_max_bytes_when_available':16777216,'no_buffer_resize':True},
      'scope':'Synthetic verified-feedback stream and mechanical eviction, not arbitrary lifelong-learning quality or process memory proof'}
    with a.out.open('x',encoding='utf8') as output:
        try:
            gc.collect();tracemalloc.start();before=tracemalloc.get_traced_memory()[0];process_before=working_set();updates=0;started=time.perf_counter()
            for i in range(200,5200):updates+=int(learn(i).updated)
            assert hashlib.sha256(memory._weights.tobytes()).hexdigest()!=before_hash and updates>0
            for i in range(2000):
                memory.recall_exact(positive);memory.recall_exact(negative)
                key=MemoryKey('volatile',surface='observation '+str(i));memory.remember(key,str(i).encode())
                memory.link(positive,'observed',key);memory.prune_relations()
            assert memory.recall_exact(positive) is not None and memory.recall_exact(negative) is not None
            assert all(entry.value==b'1999' or entry.value.isdigit() for _,_,entry in memory.neighbors(positive,'observed'))
            gc.collect();current,peak=tracemalloc.get_traced_memory();process_after=working_set();tracemalloc.stop()
            growth=current-before;private_growth=process_after['private_bytes']-process_before['private_bytes'] if process_after and process_before else None
            assert growth<=65536,growth
            if private_growth is not None:assert private_growth<=16777216,private_growth
            current_arrays=[memory._weights,memory._gradient,memory._identities,memory._seen,memory._support,memory._operator_support,
                            memory._facts._arena,memory._facts._index,memory._facts._index_scratch,memory._facts._scratch,
                            memory._edges._arena,memory._edges._index,memory._edges._index_scratch,memory._edges._scratch]
            assert memory.buffer_bytes()==budget and {id(x) for x in current_arrays}==identities
            report.update(all_pass=True,supervised_updates=updates,traced_retained_growth_bytes=growth,traced_peak_bytes=peak,
                          private_growth_bytes=private_growth,wall_seconds_with_tracing=time.perf_counter()-started,
                          facts_retained=memory._facts.stats()['entries'],live_relations=len(memory.neighbors(positive)))
        except Exception as error:report['error']=type(error).__name__+': '+str(error);raise
        finally:
            if tracemalloc.is_tracing():tracemalloc.stop()
            json.dump(report,output,indent=2);output.flush()
    print(json.dumps({k:report[k] for k in ['all_pass','explicit_buffer_bytes','supervised_updates','traced_retained_growth_bytes','private_growth_bytes']}))
if __name__=='__main__':main()
