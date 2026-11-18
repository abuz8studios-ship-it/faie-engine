"""Semantic state, independent finite-difference learning and lifecycle gates."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,hashlib,json,math,shutil,struct,sys,tempfile,threading
from unittest.mock import patch

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--scratch-directory',type=Path,required=True);a=p.parse_args()
    here=Path(__file__).resolve();modules=here.parent
    if not (modules/'faie_semantic_memory.py').exists():modules=modules.parent/'engine/ds41'
    sys.path.insert(0,str(modules));from faie_semantic_memory import SemanticMemory
    from faie_memory_arena import MemoryKey
    folder=Path(tempfile.mkdtemp(prefix='semantic_core_',dir=a.scratch_directory.resolve()))
    report={'module_sha256':hashlib.sha256((modules/'faie_semantic_memory.py').read_bytes()).hexdigest(),
      'gate_sha256':hashlib.sha256(here.read_bytes()).hexdigest(),'all_pass':False,'cases':[]}
    def record(name,**fields):report['cases'].append({'name':name,'pass':True,**fields})
    def reject(name,kind,fn):
        try:fn()
        except kind:record(name)
        else:raise AssertionError(name)
    def create(**kw):return SemanticMemory(capacity=4,edge_capacity=4,features=128,dimensions=8,max_features=128,**kw)
    def key(text,root='',sense=''):return MemoryKey('controlled',root=root,sense=sense,surface=text)
    with a.out.open('x',encoding='utf8') as output:
        try:
            for kwargs in [dict(capacity=0),dict(features=63),dict(dimensions=3),dict(learning_rate=0),dict(threshold=float('nan')),dict(min_margin=-1),dict(observed_only=1),dict(max_features=8193),dict(capacity=4096,edge_capacity=16384,key_bytes=4096,value_bytes=65535)]:
                reject('Admission '+str(kwargs), (ValueError,TypeError),lambda kwargs=kwargs:SemanticMemory(**kwargs))
            memory=create();a_key=key('red light');b_key=key('green light')
            memory.remember(a_key,b'stop');memory.remember(b_key,b'go');before=memory.buffer_bytes()
            assert memory.retrieve('red light').value==b'stop' and memory.retrieve('new question') is None
            record('Exact fallback works before encoder training; random embeddings are not accepted semantics')
            reject('Missing positive feedback',KeyError,lambda:memory.learn('query',key('missing'),b_key))
            reject('Identical positive/negative labels',ValueError,lambda:memory.learn('query',a_key,a_key))
            reject('Oversized semantic input',ValueError,lambda:memory.retrieve('x'*9000))
            reject('Unknown query constraint',TypeError,lambda:memory.retrieve('query',made_up='x'))
            reject('Invalid canonical key is not inserted',ValueError,lambda:memory.remember(key(''),b'x'))
            # Independently estimate derivatives from central finite differences,
            # rather than repeating the implemented analytic formula.
            query='halt at a red light';sparse=[memory._sparse(query),memory._sparse(a_key.surface,a_key),memory._sparse(b_key.surface,b_key)]
            def loss():
                q,p,n=[memory._embed(s)[0] for s in sparse]
                return max(0.,1.5-sum(x*y for x,y in zip(q,p))+sum(x*y for x,y in zip(q,n)))
            initial=list(memory._weights);numeric=[];epsilon=.001
            for i,value in enumerate(initial):
                memory._weights[i]=value+epsilon;plus=loss();memory._weights[i]=value-epsilon;minus=loss();memory._weights[i]=value
                numeric.append((plus-minus)/(2*epsilon))
            before_loss=loss();result=memory.learn(query,a_key,b_key,margin=1.5)
            delta=[x-y for x,y in zip(initial,memory._weights)]
            cosine=sum(x*y for x,y in zip(delta,numeric))/math.sqrt(sum(x*x for x in delta)*sum(x*x for x in numeric))
            assert cosine>.9999 and loss()<before_loss and result.updated
            assert not any(memory._gradient) and memory.buffer_bytes()==before
            record('Supervised update agrees with independent finite-difference gradient and reduces loss',gradient_cosine=cosine)
            memory.link(a_key,'opposite',b_key);assert memory.neighbors(a_key,'opposite')[0][1]==b_key
            memory.remember(b_key,b'corrected');assert memory.neighbors(a_key)==() and memory.prune_relations()==1
            assert memory.recall_exact(b_key).value==b'corrected'
            record('Correction returns current value and invalidates old typed links')
            memory.link(a_key,'opposite',b_key);memory.forget(b_key)
            assert memory.neighbors(a_key)==() and memory.retrieve('green light') is None
            assert memory.prune_relations()==1
            record('Forget removes payload and invalidates relation endpoints')
            # Force slot reuse: old links must never attach to unrelated records.
            memory.remember(b_key,b'go');memory.link(a_key,'opposite',b_key)
            for i in range(8):memory.remember(key('new surface '+str(i)),str(i).encode())
            assert memory.neighbors(a_key)==() and memory.prune_relations()==1 and memory.buffer_bytes()==before
            record('Eviction/slot reuse cannot resurrect old relations; buffers unchanged')
            memory=create();knowledge=key('عِلْم ومعرفة','علم','knowledge');flag=key('عَلَم وراية','علم','flag')
            memory.remember(knowledge,b'knowledge');memory.remember(flag,b'flag')
            assert memory.decide('علم').reason=='ambiguous_root'
            assert memory.retrieve('عِلْم ومعرفة').value==b'knowledge' and memory.retrieve('عَلَم وراية').value==b'flag'
            record('Same Arabic root and distinct annotated senses remain separate')
            reject('Typed relation label budget',ValueError,lambda:memory.link(knowledge,'r'*49,flag))
            reject('Missing relation endpoint',KeyError,lambda:memory.link(knowledge,'same',key('missing')))
            memory.link(knowledge,'distinct-sense',flag);memory.learn('knowledge',knowledge,flag)
            snapshot=folder/'valid';memory.save_new(snapshot);clone=SemanticMemory.load(snapshot)
            assert clone._weights.tobytes()==memory._weights.tobytes() and clone._support==memory._support
            assert clone._operator_support==memory._operator_support and clone.neighbors(knowledge)==memory.neighbors(knowledge)
            assert clone.rank('knowledge')==memory.rank('knowledge') and clone.buffer_bytes()==memory.buffer_bytes()
            record('Encoder, evidence, exact facts and relations survive checkpoint roundtrip')
            reject('Checkpoint refuses overwrite',FileExistsError,lambda:memory.save_new(snapshot))
            raw=(snapshot/'encoder.bin').read_bytes();(snapshot/'encoder.bin').write_bytes(raw[:-1])
            reject('Truncated learned state rejected',ValueError,lambda:SemanticMemory.load(snapshot));(snapshot/'encoder.bin').write_bytes(raw)
            bad=bytearray(raw);bad[-33]^=1;(snapshot/'encoder.bin').write_bytes(bad)
            reject('Corrupted learned state rejected',ValueError,lambda:SemanticMemory.load(snapshot));(snapshot/'encoder.bin').write_bytes(raw)
            # Correct checksum must not make invalid model weights admissible.
            size=struct.unpack_from('<I',raw,8)[0];bad=bytearray(raw);struct.pack_into('<f',bad,12+size,float('nan'))
            bad[-32:]=hashlib.blake2b(bad[:-32],digest_size=32).digest();(snapshot/'encoder.bin').write_bytes(bad)
            reject('Checksummed NaN encoder rejected',ValueError,lambda:SemanticMemory.load(snapshot));(snapshot/'encoder.bin').write_bytes(raw)
            facts=(snapshot/'facts.bin').read_bytes();(snapshot/'facts.bin').write_bytes(facts+b'x')
            reject('Mismatched exact fact checkpoint rejected',ValueError,lambda:SemanticMemory.load(snapshot));(snapshot/'facts.bin').write_bytes(facts)
            concurrent=create()
            def update(i):
                k=key('record '+str(i))
                for j in range(10):concurrent.remember(k,str(j).encode())
            with ThreadPoolExecutor(4) as pool:list(pool.map(update,range(4)))
            for i in range(4):assert concurrent.recall_exact(key('record '+str(i))).value==b'9'
            assert not hasattr(concurrent,'__dict__')
            record('Concurrent exact updates and fixed state attributes')
            memory.threshold=-1.;memory.min_margin=0.
            top=memory.rank('knowledge')[0];entered=threading.Event();release=threading.Event();writer_started=threading.Event();written=threading.Event()
            original_rank=SemanticMemory.rank;reads=[]
            def paused_rank(self,*args,**kwargs):
                if self is memory:
                    entered.set();assert release.wait(2)
                return original_rank(self,*args,**kwargs)
            def writer():
                writer_started.set();memory.remember(top.key,b'concurrent-correction');written.set()
            with patch.object(SemanticMemory,'rank',paused_rank):
                reader=threading.Thread(target=lambda:reads.append(memory.decide('knowledge')));reader.start();assert entered.wait(2)
                updating=threading.Thread(target=writer);updating.start();assert writer_started.wait(2)
                assert not written.wait(.05),'Writer interleaved ranking and admission'
                release.set();reader.join(2);updating.join(2)
                assert not reader.is_alive() and not updating.is_alive() and written.is_set()
            assert reads and reads[0].hit and reads[0].hit.value==top.value
            assert memory.recall_exact(top.key).value==b'concurrent-correction'
            record('Semantic ranking/admission and returned fact form one consistent locked read')
            report['all_pass']=True
        except Exception as error:report['error']=type(error).__name__+': '+str(error);raise
        finally:json.dump(report,output,indent=2,ensure_ascii=False);output.flush()
    print(json.dumps({'checks':len(report['cases']),'all_pass':report['all_pass']}))
if __name__=='__main__':main()
