"""Persistence, corruption and independent state reconstruction controls."""
import argparse,hashlib,json,random,struct,sys,tempfile
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--scratch-directory',type=Path,required=True);a=p.parse_args()
    gate=Path(__file__).resolve();modules=gate.parent
    if not (modules/'faie_memory_arena.py').exists():modules=modules.parent/'engine/ds41'
    sys.path.insert(0,str(modules));from faie_memory_arena import MemoryArena,MemoryKey
    folder=Path(tempfile.mkdtemp(prefix='memory_snapshot_fixture_',dir=a.scratch_directory.resolve()))
    header=struct.Struct('<BBHQQQIIHH');rng=random.Random(71333)
    report={'module_sha256':hashlib.sha256((modules/'faie_memory_arena.py').read_bytes()).hexdigest(),
      'gate_sha256':hashlib.sha256(gate.read_bytes()).hexdigest(),'cases':[],'all_pass':False,'fixture_directory':str(folder),
      'scope':'Exact persistence and validation controls; checksum detects corruption, not authenticity'}
    def record(name,**fields):report['cases'].append({'name':name,'pass':True,**fields})
    def key(i):return MemoryKey('Arabic','علم','فِعْل','knowledge',str(i)+'عِلْم')
    def reject(name,raw):
        path=folder/(str(len(report['cases']))+'.bin');path.write_bytes(raw)
        try:MemoryArena.load(path)
        except (ValueError,UnicodeError):record(name)
        else:raise AssertionError('Corrupt snapshot accepted '+name)
    def split(raw):
        size=struct.unpack_from('<I',raw,8)[0];return json.loads(raw[12:12+size]),bytearray(raw[12+size:-32])
    def make(meta,payload):
        raw=json.dumps(meta,sort_keys=True,separators=(',',':')).encode();body=b'FAIEMEM1'+struct.pack('<I',len(raw))+raw+payload
        return body+hashlib.blake2b(body,digest_size=32).digest()
    with a.out.open('x',encoding='utf8') as output:
        try:
            for policy in ['lru','consolidated']:
                source=MemoryArena(16,128,64,policy=policy,lease_ticks=77)
                for repeat in range(3):
                    for i in range(6):source.put(key(i),('value'+str(i)).encode())
                source.put(key(2),b'corrected');source.delete(key(4));source.get(key(1))
                path=folder/(policy+'.bin');source.save_new(path);raw=path.read_bytes();clone=MemoryArena.load(path)
                assert clone.buffer_bytes()==source.buffer_bytes()
                for i in range(6):assert source.get(key(i),False)==clone.get(key(i),False)
                # Reader independently verifies framing, integrity and population.
                meta,payload=split(raw);assert hashlib.blake2b(raw[:-32],digest_size=32).digest()==raw[-32:]
                assert sum(header.unpack_from(payload,j*source.stride)[0] for j in range(16))==5
                record('Roundtrip exact records/revisions/protection '+policy,snapshot_bytes=len(raw),explicit_buffer_bytes=clone.buffer_bytes())
                for _ in range(1000):
                    i=rng.randrange(40);action=rng.randrange(3)
                    if action==0:
                        value=rng.randbytes(20);assert source.put(key(i),value)==clone.put(key(i),value)
                    elif action==1:assert source.get(key(i))==clone.get(key(i))
                    else:assert source.delete(key(i))==clone.delete(key(i))
                record('1000 post-reload operations preserve eviction decisions '+policy)
                try:source.save_new(path)
                except FileExistsError:pass
                else:raise AssertionError('Snapshot overwrote existing destination')
                assert path.read_bytes()==raw and not list(folder.glob('.faie-memory-*'))
                record('Snapshot refuses overwrite and removes owned temporary '+policy)
            source=MemoryArena(4,128,64,policy='consolidated')
            source.put(key(0),b'a');source.put(key(1),b'b');path=folder/'valid.bin';source.save_new(path);raw=path.read_bytes()
            reject('Bad magic',b'X'+raw[1:]);reject('Truncation',raw[:-1]);reject('Trailing bytes',raw+b'X')
            reject('Oversized metadata admission',raw[:8]+struct.pack('<I',4097)+raw[12:])
            bad=bytearray(raw);bad[-33]^=1;reject('Payload bit corruption',bad)
            for name,value in [('capacity','huge'),('capacity',65537),('entries',5),('protected_limit',4),('version',2),('tick',-1)]:
                meta,payload=split(raw);meta[name]=value;reject('Checksummed invalid metadata '+name+'='+str(value),make(meta,payload))
            meta,payload=split(raw);payload[source.stride:2*source.stride]=payload[:source.stride]
            reject('Checksummed duplicate exact key',make(meta,payload))
            meta,payload=split(raw);fields=list(header.unpack_from(payload));fields[4]=meta['tick']+1;header.pack_into(payload,0,*fields)
            reject('Checksummed future logical time',make(meta,payload))
            meta,payload=split(raw);payload[-1]=1;reject('Checksummed inactive record data',make(meta,payload))
            meta,payload=split(raw);fields=list(header.unpack_from(payload));fields[2]=7;header.pack_into(payload,0,*fields)
            reject('Checksummed reserved header bits',make(meta,payload))
            meta,payload=split(raw);meta['entries']=1;reject('Checksummed population mismatch',make(meta,payload))
            report['all_pass']=True
        except Exception as error:report['error']=type(error).__name__+': '+str(error);raise
        finally:json.dump(report,output,indent=2);output.flush()
    print(json.dumps({'checks':len(report['cases']),'all_pass':report['all_pass']}))
if __name__=='__main__':main()
