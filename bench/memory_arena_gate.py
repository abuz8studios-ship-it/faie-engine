"""Independent state-machine oracle and fixed-buffer/Arabic ambiguity controls."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import argparse,hashlib,json,random,sys

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    here=Path(__file__).resolve();modules=here.parent
    if not (modules/'faie_memory_arena.py').exists():modules=modules.parent/'engine/ds41'
    sys.path.insert(0,str(modules))
    from faie_memory_arena import MemoryArena,MemoryKey
    report={'component':'Original fixed-buffer exact memory and two-tier retention baseline',
      'module_sha256':hashlib.sha256((modules/'faie_memory_arena.py').read_bytes()).hexdigest(),
      'gate_sha256':hashlib.sha256(here.read_bytes()).hexdigest(),'seed':91037,'cases':[],'all_pass':False,
      'scope':'Exact records, buffer capacities, state-machine correctness; not learned semantics, inference or process-RSS proof'}
    def record(name,**fields):report['cases'].append({'name':name,'pass':True,**fields})
    def reject(name,kind,fn):
        try:fn()
        except kind:record(name)
        else:raise AssertionError('Expected rejection '+name)
    def key(i):return MemoryKey('fact',surface=str(i))
    with a.out.open('x',encoding='utf8') as output:
        try:
            for kwargs in [dict(capacity=0),dict(key_bytes=9),dict(value_bytes=0),dict(capacity=True),dict(policy='guess'),dict(protected_fraction=float('nan')),dict(protected_fraction=1),dict(lease_ticks=0),dict(confirmation_threshold=1),dict(capacity=65536,key_bytes=65535,value_bytes=65535)]:
                reject('Admission '+str(kwargs),ValueError,lambda kwargs=kwargs:MemoryArena(**kwargs))
            arena=MemoryArena(8,128,128);before=arena.stats()
            for name,kind,fn in [
                ('Oversized key',ValueError,lambda:arena.put(MemoryKey('a'*129),b'v')),
                ('Oversized UTF8 key',ValueError,lambda:arena.put(MemoryKey('ع'*80),b'v')),
                ('Oversized value',ValueError,lambda:arena.put(key(1),b'v'*129)),
                ('Wrong key type',TypeError,lambda:arena.put('raw',b'v')),
                ('Wrong value type',TypeError,lambda:arena.put(key(1),'text')),
                ('Wrong key field type',TypeError,lambda:arena.put(MemoryKey(3),b'v')),
                ('Malformed UTF8 source',UnicodeEncodeError,lambda:arena.put(MemoryKey('\ud800'),b'v')),
                ('Nonboolean touch',TypeError,lambda:arena.get(key(1),touch=1))]:
                reject(name,kind,fn);assert arena.stats()==before
            # Same roots need not denote the same sense, pattern or surface.
            keys=[MemoryKey('Arabic','علم','فِعْل','knowledge','عِلْم'),MemoryKey('Arabic','علم','فَعَل','flag','عَلَم'),MemoryKey('Arabic','علم','فِعْل','knowledge','علم'),MemoryKey('code',surface='x != y'),MemoryKey('code',surface='x == y')]
            for i,k in enumerate(keys):arena.put(k,('exact:'+k.surface).encode('utf8'))
            for k in keys:assert arena.get(k).value==('exact:'+k.surface).encode('utf8')
            assert arena.get(MemoryKey('Arabic','علم','فِعْل','unknown','عِلْم')) is None
            record('Arabic pattern/sense/diacritics and code operators remain exact; unknown abstains')
            empty=key(99);arena.put(empty,b'');assert arena.get(empty).value==b''
            assert arena.delete(empty) and not arena.delete(empty) and arena.get(empty) is None
            record('Empty bytes are distinct from absent; deletion is exact')
            # Deliberately force hash collisions; comparison must use full keys.
            with patch.object(MemoryArena,'_hash',staticmethod(lambda raw:7)):
                collided=MemoryArena(16,64,64)
                for i in range(32):collided.put(key(i),str(i).encode())
                for i in range(16,32):assert collided.get(key(i),False).value==str(i).encode()
                for i in range(16):assert collided.get(key(i),False) is None
                for i in range(16,32,2):assert collided.delete(key(i))
                for i in range(32,40):collided.put(key(i),str(i).encode())
                assert collided.stats()['entries']==16
            record('Forced full hash collisions, eviction, tombstones and reuse preserve identity')
            rng=random.Random(91037);arena=MemoryArena(31,64,64);oracle=OrderedDict();versions={}
            budget=arena.buffer_bytes();buffer_lengths=sorted(map(len,[arena._arena,arena._scratch,arena._index,arena._index_scratch]))
            for step in range(6000):
                i=rng.randrange(90);k=key(i);action=rng.randrange(5)
                if action<3:
                    value=rng.randbytes(rng.randrange(0,40));had=i in oracle
                    expected_version=versions.get(i,0)+1 if not had or oracle[i]!=value else versions[i]
                    if not had:expected_version=1
                    if had:del oracle[i]
                    elif len(oracle)==31:
                        old,_=oracle.popitem(last=False);versions.pop(old,None)
                    oracle[i]=value;versions[i]=expected_version
                    result=arena.put(k,value);assert result.inserted==(not had)
                elif action==3:
                    actual=arena.get(k)
                    if i in oracle:
                        assert actual.value==oracle[i] and actual.revision==versions[i];oracle.move_to_end(i)
                    else:assert actual is None
                else:
                    had=i in oracle;assert arena.delete(k)==had
                    oracle.pop(i,None);versions.pop(i,None)
                assert arena.stats()['entries']==len(oracle) and arena.buffer_bytes()==budget
                if step%100==0:
                    for j in range(90):
                        actual=arena.get(key(j),False)
                        assert (actual.value if actual else None)==oracle.get(j)
            assert sorted(map(len,[arena._arena,arena._scratch,arena._index,arena._index_scratch]))==buffer_lengths
            record('6000 operations agree with independent OrderedDict LRU oracle; buffers remain fixed',explicit_buffer_bytes=budget)
            arena=MemoryArena(8,64,64,policy='consolidated',lease_ticks=100)
            protected=key('stable')
            for _ in range(3):arena.put(protected,b'old')
            entry=arena.get(protected,False);assert entry.protected and entry.confirmations==3
            for i in range(20):arena.put(key(i),b'new')
            assert arena.get(protected,False).value==b'old'
            arena.put(protected,b'correction');entry=arena.get(protected,False)
            assert entry.value==b'correction' and entry.revision==2 and entry.confirmations==1 and not entry.protected
            record('Reinforcement protects an old record; correction resets protection and replaces stale fact')
            quota=MemoryArena(8,64,64,policy='consolidated')
            for i in range(8):
                for _ in range(3):quota.put(key(i),b'v')
            assert quota.stats()['protected_entries']==4
            record('Protected quota preserves a nonprotected adaptation region')
            expiry=MemoryArena(4,64,64,policy='consolidated',lease_ticks=5)
            for _ in range(3):expiry.put(protected,b'old')
            for i in range(20):expiry.put(key(i),b'new')
            assert expiry.get(protected,False) is None
            record('Protection expires under new updates; no immortal old facts')
            concurrent=MemoryArena(32,64,64)
            def job(i):
                for j in range(20):concurrent.put(key(i),str(j).encode())
            with ThreadPoolExecutor(8) as executor:list(executor.map(job,range(16)))
            for i in range(16):assert concurrent.get(key(i),False).value==b'19'
            assert concurrent.stats()['entries']==16
            record('Concurrent updates preserve exact identities and final revisions')
            arena=MemoryArena(2,64,64);arena.put(key(0),b'0');arena._tick=(1<<64)-1;before=bytes(arena._arena)
            reject('Clock exhaustion fails before storage mutation',OverflowError,lambda:arena.put(key(1),b'1'))
            assert bytes(arena._arena)==before
            report['all_pass']=True
        except Exception as error:report['error']=type(error).__name__+': '+str(error);raise
        finally:json.dump(report,output,indent=2,ensure_ascii=False);output.flush()
    print(json.dumps({'checks':len(report['cases']),'all_pass':report['all_pass']}))
if __name__=='__main__':main()
