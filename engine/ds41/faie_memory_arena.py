"""Original FAIE fixed-buffer exact memory and two-tier retention experiment.

Python standard-library runtime. No learned embeddings, semantic inference,
external history, model modification or infinite-memory claim. Exact typed keys
are supplied by the caller; morphology is not inferred by this module.
"""
from dataclasses import dataclass
import hashlib
import hmac
import json
import os
from pathlib import Path
import struct
import tempfile
import threading

_HEADER=struct.Struct('<BBHQQQIIHH')
_INDEX=struct.Struct('<I')
_TOMBSTONE=0xffffffff
_MAX_TICK=(1<<64)-1

@dataclass(frozen=True)
class MemoryKey:
    namespace:str
    root:str=''
    pattern:str=''
    sense:str=''
    surface:str=''
    def encode(self,limit):
        result=bytearray()
        for text in (self.namespace,self.root,self.pattern,self.sense,self.surface):
            if not isinstance(text,str):raise TypeError('Memory key fields must be strings')
            # Bound before encoding, then bound the actual UTF8 representation.
            if len(text)>limit:raise ValueError('Memory key exceeds byte budget')
            raw=text.encode('utf8')
            if len(raw)>65535 or len(result)+2+len(raw)>limit:raise ValueError('Memory key exceeds byte budget')
            result.extend(struct.pack('<H',len(raw)));result.extend(raw)
        return bytes(result)
    @classmethod
    def decode(cls,raw):
        fields=[];position=0
        for _ in range(5):
            if position+2>len(raw):raise ValueError('Truncated typed key')
            count=struct.unpack_from('<H',raw,position)[0];position+=2
            if position+count>len(raw):raise ValueError('Truncated typed key field')
            fields.append(raw[position:position+count].decode('utf8'));position+=count
        if position!=len(raw):raise ValueError('Trailing typed key bytes')
        return cls(*fields)

@dataclass(frozen=True)
class MemoryEntry:
    value:bytes
    revision:int
    confirmations:int
    protected:bool

@dataclass(frozen=True)
class PutResult:
    inserted:bool
    changed:bool
    evicted:bool

class MemoryArena:
    __slots__=('capacity','key_bytes','value_bytes','stride','table_size','policy',
               'confirmation_threshold','protected_limit','lease_ticks','_arena',
               '_index','_index_scratch','_scratch','_lock','_tick','_size','_tombs')
    def __init__(self,capacity=1024,key_bytes=256,value_bytes=512,policy='lru',
                 confirmation_threshold=3,protected_fraction=.5,lease_ticks=4096):
        for value,minimum,maximum in [(capacity,1,65536),(key_bytes,10,65535),(value_bytes,1,65535),
                                      (confirmation_threshold,2,0xffffffff),(lease_ticks,1,_MAX_TICK)]:
            if type(value)is not int or not minimum<=value<=maximum:raise ValueError('Invalid arena capacity/policy parameter')
        if policy not in ('lru','consolidated'):raise ValueError('Unsupported retention policy')
        if isinstance(protected_fraction,bool) or not isinstance(protected_fraction,(float,int)) or not 0<=protected_fraction<1:raise ValueError('Invalid protected fraction')
        self.capacity=capacity;self.key_bytes=key_bytes;self.value_bytes=value_bytes
        self.stride=_HEADER.size+key_bytes+value_bytes;self.table_size=1
        while self.table_size<2*capacity:self.table_size*=2
        total=(capacity+1)*self.stride+8*self.table_size
        if total>64*1024*1024:raise ValueError('Arena exceeds explicit 64MiB buffer budget')
        self.policy=policy;self.confirmation_threshold=confirmation_threshold
        self.protected_limit=int(capacity*protected_fraction);self.lease_ticks=lease_ticks
        self._arena=bytearray(capacity*self.stride);self._scratch=bytearray(self.stride)
        self._index=bytearray(self.table_size*4);self._index_scratch=bytearray(self.table_size*4)
        self._lock=threading.RLock();self._tick=0;self._size=0;self._tombs=0
    @staticmethod
    def _hash(raw):return int.from_bytes(hashlib.blake2b(raw,digest_size=8).digest(),'little')
    def _key(self,key):
        if not isinstance(key,MemoryKey):raise TypeError('Expected typed MemoryKey')
        return key.encode(self.key_bytes)
    def _header(self,slot):return _HEADER.unpack_from(self._arena,slot*self.stride)
    def _find(self,raw,digest):
        first_tomb=None
        for step in range(self.table_size):
            position=(digest+step)&(self.table_size-1);value=_INDEX.unpack_from(self._index,position*4)[0]
            if value==0:return None,first_tomb if first_tomb is not None else position
            if value==_TOMBSTONE:
                if first_tomb is None:first_tomb=position
                continue
            slot=value-1;header=self._header(slot)
            if header[0] and header[3]==digest and header[8]==len(raw):
                start=slot*self.stride+_HEADER.size
                if self._arena[start:start+len(raw)]==raw:return slot,position
        if first_tomb is None:raise RuntimeError('Arena index invariant failed')
        return None,first_tomb
    def _protected(self,header,tick):return bool(header[1]&1 and tick-header[5]<=self.lease_ticks)
    def _next_tick(self):
        if self._tick==_MAX_TICK:raise OverflowError('Arena logical clock exhausted')
        return self._tick+1
    def _reindex(self):
        for i in range(len(self._index_scratch)):self._index_scratch[i]=0
        for slot in range(self.capacity):
            h=self._header(slot)
            if not h[0]:continue
            for step in range(self.table_size):
                position=(h[3]+step)&(self.table_size-1)
                if not _INDEX.unpack_from(self._index_scratch,position*4)[0]:
                    _INDEX.pack_into(self._index_scratch,position*4,slot+1);break
        self._index,self._index_scratch=self._index_scratch,self._index;self._tombs=0
    def put(self,key,value):
        raw=self._key(key)
        if not isinstance(value,bytes):raise TypeError('Exact memory values must be bytes')
        if len(value)>self.value_bytes:raise ValueError('Memory value exceeds byte budget')
        digest=self._hash(raw)
        with self._lock:
            tick=self._next_tick();slot,position=self._find(raw,digest);inserted=slot is None;changed=True;evicted=False
            confirmations=1;revision=1;protected=False
            if slot is not None:
                h=self._header(slot);start=slot*self.stride+_HEADER.size+self.key_bytes
                changed=self._arena[start:start+h[9]]!=value
                confirmations=1 if changed else min(h[6]+1,0xffffffff)
                revision=h[7]+int(changed)
                if revision>0xffffffff:raise OverflowError('Memory revision exhausted')
                protected=not changed and self._protected(h,tick)
            elif self._size<self.capacity:
                slot=next(i for i in range(self.capacity) if not self._header(i)[0])
            else:
                slot=min(range(self.capacity),key=lambda i:(self._protected(self._header(i),tick),self._header(i)[4],i))
                evicted=True
            if self.policy=='consolidated' and confirmations>=self.confirmation_threshold and not protected:
                count=sum(self._protected(self._header(i),tick) for i in range(self.capacity) if self._header(i)[0] and i!=slot)
                protected=count<self.protected_limit
            # Prepare the bounded replacement completely before mutating storage.
            for i in range(self.stride):self._scratch[i]=0
            _HEADER.pack_into(self._scratch,0,1,int(protected),0,digest,tick,tick,confirmations,revision,len(raw),len(value))
            self._scratch[_HEADER.size:_HEADER.size+len(raw)]=raw
            start=_HEADER.size+self.key_bytes;self._scratch[start:start+len(value)]=value
            if evicted:
                old=self._header(slot);start=slot*self.stride+_HEADER.size
                old_raw=bytes(self._arena[start:start+old[8]]);found,old_position=self._find(old_raw,old[3]);assert found==slot
                _INDEX.pack_into(self._index,old_position*4,_TOMBSTONE);self._tombs+=1
                _,position=self._find(raw,digest)
            existing=_INDEX.unpack_from(self._index,position*4)[0]
            if existing==_TOMBSTONE:self._tombs-=1
            self._arena[slot*self.stride:(slot+1)*self.stride]=self._scratch
            _INDEX.pack_into(self._index,position*4,slot+1)
            self._tick=tick;self._size+=int(inserted and not evicted)
            if self._tombs>self.table_size//4:self._reindex()
            return PutResult(inserted,changed,evicted)
    def get(self,key,touch=True):
        raw=self._key(key);digest=self._hash(raw)
        if type(touch)is not bool:raise TypeError('Touch flag must be boolean')
        with self._lock:
            slot,_=self._find(raw,digest)
            if slot is None:return None
            h=list(self._header(slot))
            if touch:h[4]=self._next_tick();self._tick=h[4];_HEADER.pack_into(self._arena,slot*self.stride,*h)
            start=slot*self.stride+_HEADER.size+self.key_bytes
            return MemoryEntry(bytes(self._arena[start:start+h[9]]),h[7],h[6],self._protected(h,self._tick))
    def delete(self,key):
        raw=self._key(key);digest=self._hash(raw)
        with self._lock:
            slot,position=self._find(raw,digest)
            if slot is None:return False
            for i in range(self.stride):self._arena[slot*self.stride+i]=0
            _INDEX.pack_into(self._index,position*4,_TOMBSTONE);self._size-=1;self._tombs+=1
            if self._tombs>self.table_size//4:self._reindex()
            return True
    def buffer_bytes(self):
        with self._lock:return sum(map(len,(self._arena,self._scratch,self._index,self._index_scratch)))
    def stats(self):
        with self._lock:return {'entries':self._size,'capacity':self.capacity,'explicit_buffer_bytes':self.buffer_bytes(),
            'index_tombstones':self._tombs,'logical_tick':self._tick,'protected_entries':sum(self._protected(self._header(i),self._tick) for i in range(self.capacity) if self._header(i)[0])}
    def save_new(self,path):
        """Publish a complete new snapshot; refuse to replace an existing file.

        Uses a same-directory temporary and Windows no-replace rename or POSIX
        hard-link publication. Unsupported publication raises rather than
        weakening the no-overwrite guarantee.
        """
        path=Path(path)
        with self._lock:
            metadata={k:getattr(self,k) for k in ['capacity','key_bytes','value_bytes','policy','confirmation_threshold','protected_limit','lease_ticks']}
            metadata.update(tick=self._tick,entries=self._size,version=1)
            raw=json.dumps(metadata,sort_keys=True,separators=(',',':')).encode('utf8')
            prefix=b'FAIEMEM1'+struct.pack('<I',len(raw))+raw
            digest=hashlib.blake2b(digest_size=32);digest.update(prefix)
            fd,temp=tempfile.mkstemp(prefix='.faie-memory-',dir=path.parent)
            try:
                with os.fdopen(fd,'wb') as file:
                    file.write(prefix);view=memoryview(self._arena)
                    for start in range(0,len(view),8192):
                        chunk=view[start:start+8192];digest.update(chunk);file.write(chunk)
                    file.write(digest.digest());file.flush();os.fsync(file.fileno())
                if os.name=='nt':os.rename(temp,path)
                else:os.link(temp,path)
            finally:
                try:os.unlink(temp)
                except FileNotFoundError:pass
    @classmethod
    def load(cls,path):
        """Bounded snapshot reader with integrity, shape and state validation."""
        def unique(pairs):
            result={}
            for key,value in pairs:
                if key in result:raise ValueError('Duplicate snapshot metadata')
                result[key]=value
            return result
        with Path(path).open('rb') as file:
            identity=os.fstat(file.fileno())
            prefix=file.read(12)
            if len(prefix)!=12 or prefix[:8]!=b'FAIEMEM1':raise ValueError('Invalid memory snapshot magic')
            length=struct.unpack_from('<I',prefix,8)[0]
            if not 1<=length<=4096:raise ValueError('Snapshot metadata exceeds budget')
            raw=file.read(length)
            if len(raw)!=length:raise ValueError('Truncated snapshot metadata')
            meta=json.loads(raw.decode('utf8'),object_pairs_hook=unique)
            required={'capacity','key_bytes','value_bytes','policy','confirmation_threshold','protected_limit','lease_ticks','tick','entries','version'}
            if not isinstance(meta,dict) or set(meta)!=required or type(meta['version'])is not int or meta['version']!=1:raise ValueError('Unsupported snapshot schema')
            if type(meta['capacity'])is not int or not 1<=meta['capacity']<=65536:raise ValueError('Invalid snapshot capacity')
            for name,minimum,maximum in [('capacity',1,65536),('key_bytes',10,65535),('value_bytes',1,65535),('confirmation_threshold',2,0xffffffff),('lease_ticks',1,_MAX_TICK),('tick',0,_MAX_TICK),('entries',0,meta['capacity']),('protected_limit',0,meta['capacity']-1)]:
                value=meta[name]
                if type(value)is not int or not minimum<=value<=maximum:raise ValueError('Invalid snapshot dimensions/state')
            payload=meta['capacity']*(_HEADER.size+meta['key_bytes']+meta['value_bytes'])
            if identity.st_size!=12+length+payload+32:raise ValueError('Snapshot file length mismatch')
            memory=cls(**{name:meta[name] for name in ['capacity','key_bytes','value_bytes','policy','confirmation_threshold','lease_ticks']},protected_fraction=0)
            memory.protected_limit=meta['protected_limit'];memory._tick=meta['tick']
            digest=hashlib.blake2b(digest_size=32);digest.update(prefix);digest.update(raw)
            view=memoryview(memory._arena)
            for start in range(0,payload,8192):
                chunk=view[start:min(start+8192,payload)]
                if file.readinto(chunk)!=len(chunk):raise ValueError('Truncated snapshot records')
                digest.update(chunk)
            if not hmac.compare_digest(digest.digest(),file.read(32)):raise ValueError('Memory snapshot integrity mismatch')
            after=os.fstat(file.fileno())
            if (identity.st_size,identity.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('Snapshot changed during read')
        for slot in range(memory.capacity):
            h=memory._header(slot);start=slot*memory.stride
            if h[0]==0:
                if any(view[start:start+memory.stride]):raise ValueError('Inactive record contains data')
                continue
            if h[0]!=1 or h[1] not in (0,1) or h[2]!=0 or not 1<=h[5]<=h[4]<=memory._tick or not h[6] or not h[7] or not 10<=h[8]<=memory.key_bytes or h[9]>memory.value_bytes:raise ValueError('Invalid snapshot record state')
            if h[1] and (memory.policy!='consolidated' or h[6]<memory.confirmation_threshold):raise ValueError('Invalid protected record')
            key_start=start+_HEADER.size;value_start=key_start+memory.key_bytes
            key_raw=bytes(view[key_start:key_start+h[8]])
            MemoryKey.decode(key_raw)
            if memory._hash(key_raw)!=h[3] or any(view[key_start+h[8]:value_start]) or any(view[value_start+h[9]:start+memory.stride]):raise ValueError('Invalid snapshot key/padding')
            found,position=memory._find(key_raw,h[3])
            if found is not None:raise ValueError('Duplicate exact snapshot key')
            _INDEX.pack_into(memory._index,position*4,slot+1);memory._size+=1
        if memory._size!=meta['entries'] or memory.stats()['protected_entries']>memory.protected_limit:raise ValueError('Snapshot population/quota mismatch')
        return memory
