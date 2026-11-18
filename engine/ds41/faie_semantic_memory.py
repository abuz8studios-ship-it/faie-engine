"""Original bounded online semantic retriever with exact facts and typed links.

Learns a shared sparse-feature encoder using supervised contrastive triplets.
This is a learned retrieval subsystem, not LLM weight training or general Arabic
understanding. Python standard library only; no external embedding model/code.
"""
from array import array
from dataclasses import dataclass
import hashlib,hmac,json,math,os,random,struct,sys,threading,unicodedata
from pathlib import Path
from faie_memory_arena import MemoryArena,MemoryKey,_HEADER

@dataclass(frozen=True)
class SemanticHit:
    key:MemoryKey
    value:bytes
    revision:int
    score:float
    margin:float
    method:str='learned'

@dataclass(frozen=True)
class LearningResult:
    loss:float
    updated:bool
    steps:int

@dataclass(frozen=True)
class RecallDecision:
    hit:object
    reason:str

def _file_hash(path):
    digest=hashlib.blake2b(digest_size=32)
    with Path(path).open('rb') as file:
        while True:
            block=file.read(8192)
            if not block:break
            digest.update(block)
    return digest.hexdigest()

def _unique(pairs):
    result={}
    for key,value in pairs:
        if key in result:raise ValueError('Duplicate semantic metadata')
        result[key]=value
    return result

class SemanticMemory:
    __slots__=('_lock','capacity','edge_capacity','key_bytes','value_bytes','features','dimensions','seed','learning_rate',
               'threshold','min_margin','max_text_bytes','max_features','steps','_next_identity','observed_only','english_affixes',
               '_facts','_edges','_weights','_gradient','_identities','_seen','_support','_operator_support')
    def __init__(self,capacity=64,edge_capacity=128,key_bytes=256,value_bytes=512,
                 features=1024,dimensions=24,seed=417,learning_rate=.08,
                 threshold=.72,min_margin=.08,max_text_bytes=2048,max_features=256,
                 observed_only=True,english_affixes=True,
                 _facts=None,_edges=None):
        if sys.byteorder!='little' or array('f').itemsize!=4:raise NotImplementedError('This checkpoint format requires little-endian float32')
        for value,lo,hi in [(capacity,1,4096),(edge_capacity,1,16384),(key_bytes,10,4096),(value_bytes,1,65535),
                            (features,64,8192),(dimensions,4,128),(max_text_bytes,32,8192),(max_features,8,1024),(seed,0,0xffffffff)]:
            if type(value)is not int or not lo<=value<=hi:raise ValueError('Invalid semantic capacity')
        if max_features>features:raise ValueError('Sparse feature cap exceeds vocabulary buckets')
        for value,lo,hi in [(learning_rate,0.,1.),(threshold,-1.,1.),(min_margin,0.,2.)]:
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not lo<=value<=hi:raise ValueError('Invalid semantic learning/admission setting')
        if learning_rate==0:raise ValueError('Learning rate must be positive')
        if type(observed_only)is not bool or type(english_affixes)is not bool:raise TypeError('Encoder switches must be boolean')
        def arena_bytes(n,k,v):
            size=1
            while size<2*n:size*=2
            return (n+1)*(_HEADER.size+k+v)+8*size
        total=arena_bytes(capacity,key_bytes,value_bytes)+arena_bytes(edge_capacity,128,1)+8*features*dimensions+8*capacity+4*features+capacity*((features+7)//8)+capacity
        if total>64*1024*1024:raise ValueError('Combined semantic state exceeds explicit byte budget')
        self._lock=threading.RLock();self.capacity=capacity;self.edge_capacity=edge_capacity
        self.key_bytes=key_bytes;self.value_bytes=value_bytes;self.features=features;self.dimensions=dimensions
        self.seed=seed;self.learning_rate=float(learning_rate);self.threshold=float(threshold);self.min_margin=float(min_margin)
        self.max_text_bytes=max_text_bytes;self.max_features=max_features;self.steps=0;self._next_identity=1
        self.observed_only=observed_only;self.english_affixes=english_affixes
        self._facts=_facts if _facts is not None else MemoryArena(capacity,key_bytes,value_bytes)
        self._edges=_edges if _edges is not None else MemoryArena(edge_capacity,128,1)
        if (self._facts.capacity,self._facts.key_bytes,self._facts.value_bytes)!=(capacity,key_bytes,value_bytes) or (self._edges.capacity,self._edges.key_bytes,self._edges.value_bytes)!=(edge_capacity,128,1):raise ValueError('Restored arena shapes do not match model')
        rng=random.Random(seed);scale=1/math.sqrt(dimensions)
        self._weights=array('f',(rng.uniform(-scale,scale) for _ in range(features*dimensions)))
        self._gradient=array('f',[0])*(features*dimensions);self._identities=array('Q',[0])*capacity
        self._seen=array('I',[0])*features
        self._support=bytearray(capacity*((features+7)//8))
        self._operator_support=bytearray(capacity)
        assert self.buffer_bytes()==total
    def buffer_bytes(self):
        return self._facts.buffer_bytes()+self._edges.buffer_bytes()+self._weights.itemsize*len(self._weights)+self._gradient.itemsize*len(self._gradient)+8*len(self._identities)+4*len(self._seen)+len(self._support)+len(self._operator_support)
    @staticmethod
    def _operator_kind(text):
        folded=text.casefold();words=''.join(c if c.isalnum() or unicodedata.category(c).startswith('M') else ' ' for c in folded).split()
        denial={'not','no','never','لا','ليس','ليست','لم','لن','غير'};exception={'without','دون','بدون'}
        mask=0;count=0
        for word in words:
            if word in denial:mask|=1;count+=1
            elif word in exception:mask|=2;count+=1
        if "n't" in folded or 'n’t' in folded or '!=' in folded:mask|=1;count+=1
        return mask,count
    def _slot(self,key):
        raw=self._facts._key(key);slot,_=self._facts._find(raw,self._facts._hash(raw));return slot
    def _record(self,slot):
        h=self._facts._header(slot)
        if not h[0]:return None
        start=slot*self._facts.stride+_HEADER.size
        key=MemoryKey.decode(bytes(self._facts._arena[start:start+h[8]]))
        return key,self._facts.get(key,False)
    def remember(self,key,value):
        with self._lock:
            self._facts._key(key);self._sparse(key.surface,key)
            if self._next_identity==(1<<64)-1:raise OverflowError('Semantic record identities exhausted')
            result=self._facts.put(key,value);slot=self._slot(key)
            if result.inserted:
                width=(self.features+7)//8
                for i in range(width):self._support[slot*width+i]=0
                self._operator_support[slot]=self._operator_kind(key.surface)[0]
            if result.changed:self._identities[slot]=self._next_identity;self._next_identity+=1
            return result
    def recall_exact(self,key):
        with self._lock:return self._facts.get(key)
    def forget(self,key):
        with self._lock:
            slot=self._slot(key)
            if slot is None:return False
            self._facts.delete(key);self._identities[slot]=0
            self._operator_support[slot]=0
            for i in range((self.features+7)//8):self._support[slot*((self.features+7)//8)+i]=0
            return True
    def _sparse(self,text,key=None):
        if not isinstance(text,str):raise TypeError('Semantic text must be a string')
        if len(text)>self.max_text_bytes or len(text.encode('utf8'))>self.max_text_bytes:raise ValueError('Semantic text exceeds byte budget')
        tokens=[];current='';kind=None
        for char in text:
            if char.isspace():
                if current:tokens.append(current);current='';kind=None
                continue
            this='word' if char.isalnum() or unicodedata.category(char).startswith('M') else 'symbol'
            if current and kind!=this:tokens.append(current);current=''
            current+=char.casefold();kind=this
        if current:tokens.append(current)
        if not tokens or len(tokens)>128:raise ValueError('Semantic text needs 1..128 tokens')
        counts={}
        def add(token,weight):
            digest=int.from_bytes(hashlib.blake2b(token.encode('utf8'),digest_size=8).digest(),'little')
            bucket=digest%self.features;sign=-1. if digest>>63 else 1.
            counts[bucket]=counts.get(bucket,0.)+sign*weight
        for token in tokens:
            add('w:'+token,1.)
            if self.english_affixes and token.isascii() and token.isalpha():
                variants=set()
                for suffix in ('ing','ed','s'):
                    if token.endswith(suffix) and len(token)>len(suffix)+2:
                        stem=token[:-len(suffix)];variants.add(stem)
                        if stem.endswith('i'):variants.add(stem[:-1]+'y')
                        if suffix in ('ed','ing'):variants.add(stem+'e')
                for stem in sorted(variants):add('w:'+stem,.7)
            padded='^'+token+'$'
            for width in (3,4):
                for start in range(len(padded)-width+1):add('c:'+padded[start:start+width],.2)
        for left,right in zip(tokens,tokens[1:]):add('b:'+left+'\x1f'+right,.7)
        if key is not None:
            for label,value in [('namespace',key.namespace),('root',key.root),('pattern',key.pattern),('sense',key.sense)]:
                if value:add(label+':'+value,1.)
        counts={i:v for i,v in counts.items() if v}
        if len(counts)>self.max_features:raise ValueError('Semantic feature budget exceeded; no silent truncation')
        norm=math.sqrt(sum(v*v for v in counts.values()))
        if norm<1e-12:raise ValueError('No nonzero semantic features')
        return tuple((i,v/norm) for i,v in sorted(counts.items()))
    def _embed(self,sparse,masked=False):
        vector=[0.]*self.dimensions
        for row,value in sparse:
            if masked and not self._seen[row]:continue
            offset=row*self.dimensions
            for j in range(self.dimensions):vector[j]+=value*self._weights[offset+j]
        norm=math.sqrt(sum(v*v for v in vector))
        if not math.isfinite(norm) or norm<1e-12:raise ValueError('Degenerate semantic vector')
        return [v/norm for v in vector],norm
    @staticmethod
    def _dot(a,b):return sum(x*y for x,y in zip(a,b))
    def learn(self,query,positive,negative,margin=.25):
        if isinstance(margin,bool) or not isinstance(margin,(int,float)) or not math.isfinite(margin) or not 0<margin<=2:raise ValueError('Invalid contrastive margin')
        with self._lock:
            if positive==negative:raise ValueError('Positive and negative must be distinct')
            if self._slot(positive)is None or self._slot(negative)is None:raise KeyError('Feedback requires current stored facts')
            if self.steps==(1<<64)-1:raise OverflowError('Learning step counter exhausted')
            features=[self._sparse(query),self._sparse(positive.surface,positive),self._sparse(negative.surface,negative)]
            (q,nq),(p,np),(n,nn)=[self._embed(s) for s in features]
            qp=self._dot(q,p);qn=self._dot(q,n);loss=max(0.,margin-qp+qn)
            for row in {row for sparse in features for row,_ in sparse}:self._seen[row]=min(0xffffffff,self._seen[row]+1)
            slot=self._slot(positive);width=(self.features+7)//8
            for row,_ in features[0]:self._support[slot*width+row//8]|=1<<(row%8)
            self._operator_support[slot]|=self._operator_kind(query)[0]
            if not loss:self.steps+=1;return LearningResult(0.,False,self.steps)
            derivatives=[[(n[j]-p[j]+(qp-qn)*q[j])/nq for j in range(self.dimensions)],
                         [(-q[j]+qp*p[j])/np for j in range(self.dimensions)],
                         [(q[j]-qn*n[j])/nn for j in range(self.dimensions)]]
            touched=sorted({row for sparse in features for row,_ in sparse})
            try:
                for sparse,derivative in zip(features,derivatives):
                    for row,value in sparse:
                        offset=row*self.dimensions
                        for j in range(self.dimensions):self._gradient[offset+j]+=value*derivative[j]
                norm=math.sqrt(sum(self._gradient[row*self.dimensions+j]**2 for row in touched for j in range(self.dimensions)))
                if not math.isfinite(norm):raise ValueError('Nonfinite learning gradient')
                rate=self.learning_rate*min(1.,5./max(norm,1e-12))
                for row in touched:
                    for j in range(self.dimensions):
                        i=row*self.dimensions+j;self._weights[i]=max(-8.,min(8.,self._weights[i]-rate*self._gradient[i]))
                self.steps+=1
            finally:
                for row in touched:
                    for j in range(self.dimensions):self._gradient[row*self.dimensions+j]=0.
            return LearningResult(loss,True,self.steps)
    def rank(self,text,limit=2,namespace=None,root=None,pattern=None,sense=None):
        if type(limit)is not int or not 1<=limit<=min(8,self.capacity):raise ValueError('Invalid semantic result cap')
        for value in (namespace,root,pattern,sense):
            if value is not None and not isinstance(value,str):raise TypeError('Semantic constraints must be strings')
        with self._lock:
            sparse=self._sparse(text);masked=self.observed_only and bool(self.steps)
            if masked and not any(self._seen[row] for row,_ in sparse):return ()
            query,_=self._embed(sparse,masked);ranked=[]
            for slot in range(self.capacity):
                record=self._record(slot)
                if record is None:continue
                key,entry=record
                if any(want is not None and getattr(key,name)!=want for name,want in [('namespace',namespace),('root',root),('pattern',pattern),('sense',sense)]):continue
                sparse=self._sparse(key.surface,key)
                if masked and not any(self._seen[row] for row,_ in sparse):continue
                vector,_=self._embed(sparse,masked);score=max(-1.,min(1.,self._dot(query,vector)))
                ranked.append((score,slot,key,entry))
                ranked.sort(key=lambda x:(-x[0],x[1]))
                if len(ranked)>limit+1:ranked.pop()
            ranked.sort(key=lambda x:(-x[0],x[1]));result=[]
            for i,(score,slot,key,entry) in enumerate(ranked[:limit]):
                gap=score-ranked[i+1][0] if i+1<len(ranked) else score+1.
                result.append(SemanticHit(key,entry.value,entry.revision,score,gap))
            return tuple(result)
    def _decide_locked(self,text,**constraints):
        if not isinstance(text,str):raise TypeError('Semantic text must be a string')
        if len(text)>self.max_text_bytes or len(text.encode('utf8'))>self.max_text_bytes:raise ValueError('Semantic text exceeds byte budget')
        if set(constraints)-{'namespace','root','pattern','sense'}:raise TypeError('Unknown semantic constraint')
        if any(value is not None and not isinstance(value,str) for value in constraints.values()):raise TypeError('Semantic constraints must be strings')
        # A bare shared root cannot identify one of multiple annotated senses.
        with self._lock:
            senses=set();exact=[]
            for slot in range(self.capacity):
                record=self._record(slot)
                if record is None:continue
                key,_=record
                if key.root==text.strip() and all(value is None or getattr(key,name)==value for name,value in constraints.items()):senses.add((key.pattern,key.sense))
                if key.surface==text and all(value is None or getattr(key,name)==value for name,value in constraints.items()):exact.append(record)
            if len(senses)>1:return RecallDecision(None,'ambiguous_root')
            if len(exact)>1:return RecallDecision(None,'ambiguous_surface')
            if len(exact)==1:
                key,entry=exact[0];return RecallDecision(SemanticHit(key,entry.value,entry.revision,1.,1.,'exact'),'exact')
            if not self.steps:return RecallDecision(None,'encoder_untrained')
            operator,count=self._operator_kind(text)
            if count>1:return RecallDecision(None,'operator_scope_unsupported')
        ranked=self.rank(text,limit=min(2,self.capacity),**constraints)
        if not ranked:return RecallDecision(None,'no_candidate')
        top=ranked[0]
        if top.score<self.threshold:return RecallDecision(None,'low_score')
        if top.margin<self.min_margin:return RecallDecision(None,'low_margin')
        with self._lock:
            first=self._slot(top.key)
            if first is None:return RecallDecision(None,'concurrent_fact_change')
            if operator and not self._operator_support[first]&operator:return RecallDecision(None,'operator_scope_unsupported')
            if len(ranked)>1:
                first=self._slot(top.key);second=self._slot(ranked[1].key)
                if first is None or second is None:return RecallDecision(None,'concurrent_fact_change')
                width=(self.features+7)//8;left=memoryview(self._support)[first*width:(first+1)*width];right=memoryview(self._support)[second*width:(second+1)*width]
                if any(left) and any(right) and not any(left[row//8]&(1<<(row%8)) and not right[row//8]&(1<<(row%8)) for row,_ in self._sparse(text)):
                    return RecallDecision(None,'no_distinguishing_evidence')
            current=self._facts.get(top.key,False)
            if current is None or current.revision!=top.revision or current.value!=top.value:return RecallDecision(None,'concurrent_fact_change')
        return RecallDecision(top,'learned')
    def decide(self,text,**constraints):
        with self._lock:return self._decide_locked(text,**constraints)
    def retrieve(self,text,**constraints):return self.decide(text,**constraints).hit
    def link(self,head,relation,tail):
        if not isinstance(relation,str) or not relation or len(relation.encode('utf8'))>48:raise ValueError('Relation type requires 1..48 UTF8 bytes')
        with self._lock:
            h=self._slot(head);t=self._slot(tail)
            if h is None or t is None:raise KeyError('Relation endpoints must exist')
            surface=f'{h}:{self._identities[h]}:{t}:{self._identities[t]}'
            return self._edges.put(MemoryKey('edge:'+relation,surface=surface),b'')
    def neighbors(self,head,relation=None):
        if relation is not None and not isinstance(relation,str):raise TypeError('Relation filter must be a string')
        with self._lock:
            slot=self._slot(head)
            if slot is None:return ()
            result=[]
            for i in range(self.edge_capacity):
                h=self._edges._header(i)
                if not h[0]:continue
                start=i*self._edges.stride+_HEADER.size;key=MemoryKey.decode(bytes(self._edges._arena[start:start+h[8]]))
                hs,hg,ts,tg=map(int,key.surface.split(':'))
                if hs!=slot or hg!=self._identities[slot] or not 0<=ts<self.capacity or tg!=self._identities[ts] or not tg:continue
                name=key.namespace[5:]
                if relation is not None and name!=relation:continue
                record=self._record(ts)
                if record is not None:result.append((name,record[0],record[1]))
            return tuple(result)
    def prune_relations(self):
        with self._lock:
            removed=0
            for slot in range(self.edge_capacity):
                h=self._edges._header(slot)
                if not h[0]:continue
                start=slot*self._edges.stride+_HEADER.size;key=MemoryKey.decode(bytes(self._edges._arena[start:start+h[8]]))
                hs,hg,ts,tg=map(int,key.surface.split(':'))
                if hg!=self._identities[hs] or tg!=self._identities[ts] or not hg or not tg:
                    self._edges.delete(key);removed+=1
            return removed
    def _config(self):return {name:getattr(self,name) for name in ['capacity','edge_capacity','key_bytes','value_bytes','features','dimensions','seed','learning_rate','threshold','min_margin','max_text_bytes','max_features','observed_only','english_affixes']}
    def save_new(self,path):
        path=Path(path)
        with self._lock:
            path.mkdir(exist_ok=False)
            try:
                self._facts.save_new(path/'facts.bin');self._edges.save_new(path/'edges.bin')
                meta={'config':self._config(),'steps':self.steps,'next_identity':self._next_identity,
                      'facts_hash':_file_hash(path/'facts.bin'),'edges_hash':_file_hash(path/'edges.bin'),'version':4}
                raw=json.dumps(meta,sort_keys=True,separators=(',',':')).encode('utf8');prefix=b'FAIESEM1'+struct.pack('<I',len(raw))+raw
                digest=hashlib.blake2b(digest_size=32);digest.update(prefix)
                with (path/'encoder.bin').open('xb') as file:
                    file.write(prefix)
                    for values in [self._weights,self._identities,self._seen,self._support,self._operator_support]:
                        view=memoryview(values).cast('B')
                        for start in range(0,len(view),8192):block=view[start:start+8192];file.write(block);digest.update(block)
                    file.write(digest.digest());file.flush();os.fsync(file.fileno())
            except Exception:
                for name in ['encoder.bin','edges.bin','facts.bin']:
                    try:(path/name).unlink()
                    except FileNotFoundError:pass
                path.rmdir();raise
    @classmethod
    def load(cls,path):
        path=Path(path)
        with (path/'encoder.bin').open('rb') as file:
            prefix=file.read(12)
            if len(prefix)!=12 or prefix[:8]!=b'FAIESEM1':raise ValueError('Invalid semantic checkpoint')
            length=struct.unpack_from('<I',prefix,8)[0]
            if not 1<=length<=4096:raise ValueError('Semantic metadata exceeds budget')
            raw=file.read(length);meta=json.loads(raw.decode('utf8'),object_pairs_hook=_unique)
            if not isinstance(meta,dict) or set(meta)!={'config','steps','next_identity','facts_hash','edges_hash','version'} or type(meta['version'])is not int or meta['version']!=4:raise ValueError('Invalid semantic schema')
            if not isinstance(meta['config'],dict) or set(meta['config'])!={'capacity','edge_capacity','key_bytes','value_bytes','features','dimensions','seed','learning_rate','threshold','min_margin','max_text_bytes','max_features','observed_only','english_affixes'}:raise ValueError('Invalid semantic configuration')
            for name,lo,hi in [('steps',0,(1<<64)-1),('next_identity',1,(1<<64)-1)]:
                if type(meta[name])is not int or not lo<=meta[name]<=hi:raise ValueError('Invalid learning state')
            # Validate sizes before reading any model or record payload.
            config=meta['config'];probe=cls(**config)
            expected=12+length+4*len(probe._weights)+8*probe.capacity+4*probe.features+len(probe._support)+len(probe._operator_support)+32
            if os.fstat(file.fileno()).st_size!=expected:raise ValueError('Semantic file length mismatch')
            digest=hashlib.blake2b(digest_size=32);digest.update(prefix);digest.update(raw)
            for values in [probe._weights,probe._identities,probe._seen,probe._support,probe._operator_support]:
                view=memoryview(values).cast('B')
                for start in range(0,len(view),8192):
                    block=view[start:min(start+8192,len(view))]
                    if file.readinto(block)!=len(block):raise ValueError('Truncated semantic state')
                    digest.update(block)
            if not hmac.compare_digest(digest.digest(),file.read(32)):raise ValueError('Semantic integrity mismatch')
        if any(not math.isfinite(v) or abs(v)>8 for v in probe._weights):raise ValueError('Invalid semantic encoder weights')
        for name,arena in [('facts.bin',probe._facts),('edges.bin',probe._edges)]:
            size=(path/name).stat().st_size;payload=arena.capacity*arena.stride
            if not payload+45<=size<=payload+4140:raise ValueError('Semantic arena file exceeds budget')
        if _file_hash(path/'facts.bin')!=meta['facts_hash'] or _file_hash(path/'edges.bin')!=meta['edges_hash']:raise ValueError('Mixed or corrupt semantic fact state')
        probe._facts=None;probe._edges=None
        facts=MemoryArena.load(path/'facts.bin');edges=MemoryArena.load(path/'edges.bin')
        if (facts.capacity,facts.key_bytes,facts.value_bytes)!=(probe.capacity,probe.key_bytes,probe.value_bytes) or (edges.capacity,edges.key_bytes,edges.value_bytes)!=(probe.edge_capacity,128,1) or facts.policy!='lru' or edges.policy!='lru':raise ValueError('Semantic arena configuration mismatch')
        probe._facts=facts;probe._edges=edges;probe.steps=meta['steps'];probe._next_identity=meta['next_identity']
        seen=set()
        for slot,identity in enumerate(probe._identities):
            alive=bool(facts._header(slot)[0])
            if alive!=bool(identity) or identity>=probe._next_identity or identity and identity in seen:raise ValueError('Invalid record generation state')
            if identity:seen.add(identity)
            if probe._operator_support[slot]>3 or not alive and probe._operator_support[slot]:raise ValueError('Invalid operator evidence')
            width=(probe.features+7)//8;bits=memoryview(probe._support)[slot*width:(slot+1)*width]
            if not alive and any(bits):raise ValueError('Inactive record contains semantic evidence')
            if probe.features%8 and bits[-1]&~((1<<(probe.features%8))-1):raise ValueError('Invalid support bit padding')
            if alive:
                key,_=probe._record(slot);probe._sparse(key.surface,key)
        for slot in range(edges.capacity):
            h=edges._header(slot)
            if not h[0]:continue
            start=slot*edges.stride+_HEADER.size;k=MemoryKey.decode(bytes(edges._arena[start:start+h[8]]))
            try:hs,hg,ts,tg=map(int,k.surface.split(':'))
            except (ValueError,TypeError):raise ValueError('Malformed relation state')
            if not k.namespace.startswith('edge:') or not 1<=len(k.namespace[5:].encode('utf8'))<=48 or k.root or k.pattern or k.sense or h[9] or not 0<=hs<probe.capacity or not 0<=ts<probe.capacity or not 0<hg<probe._next_identity or not 0<tg<probe._next_identity:raise ValueError('Invalid typed relation state')
        return probe
