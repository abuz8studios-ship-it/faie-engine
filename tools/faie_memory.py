"""Owner CLI for FAIE semantic recall and explicitly supplied feedback.

Feedback is an owner assertion, not automatically verified truth. Agent-facing
memory tools do not expose this mutation interface. New checkpoints never replace
existing ones; multiple snapshots consume additional disk space.
"""
import argparse,base64,hashlib,json,sys
from pathlib import Path
engine=Path(__file__).resolve().parent.parent/'engine/ds41'
if engine.is_dir():sys.path.insert(0,str(engine))
from faie_semantic_memory import SemanticMemory
from faie_memory_arena import MemoryKey

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--query');p.add_argument('--feedback',type=Path);p.add_argument('--output-checkpoint',type=Path);a=p.parse_args()
    if a.feedback and not a.output_checkpoint:p.error('Feedback requires a new output checkpoint')
    if a.output_checkpoint and not a.feedback:p.error('An output checkpoint requires explicit feedback')
    if a.output_checkpoint and a.output_checkpoint.exists():p.error('Output checkpoint already exists')
    memory=SemanticMemory.load(a.checkpoint);before=hashlib.sha256(memory._weights.tobytes()).hexdigest();results=[]
    if a.feedback:
        with a.feedback.open('rb') as file:raw=file.read(65537)
        if len(raw)>65536:raise ValueError('Feedback file exceeds byte budget')
        def unique(pairs):
            result={}
            for k,v in pairs:
                if k in result:raise ValueError('Duplicate feedback field')
                result[k]=v
            return result
        commands=json.loads(raw.decode('utf8'),object_pairs_hook=unique)
        if not isinstance(commands,list) or not 1<=len(commands)<=128:raise ValueError('Feedback needs 1..128 bounded commands')
        def key(value):
            if not isinstance(value,dict) or not {'namespace','surface'}<=set(value) or set(value)-{'namespace','surface','root','pattern','sense'}:raise ValueError('Invalid exact feedback key')
            return MemoryKey(**value)
        for command in commands:
            if not isinstance(command,dict) or command.get('owner_approved')is not True or not isinstance(command.get('source'),str) or not command['source']:raise ValueError('Feedback requires owner assertion and source')
            operation=command.get('operation')
            if operation=='remember':
                if not isinstance(command.get('value'),str):raise TypeError('Feedback values must be UTF8 text')
                result=memory.remember(key(command['key']),command['value'].encode('utf8'));results.append({'operation':operation,'changed':result.changed})
            elif operation=='learn':
                result=memory.learn(command['query'],key(command['positive']),key(command['negative']),command.get('margin',.25));results.append({'operation':operation,'updated':result.updated,'loss':result.loss})
            elif operation=='link':
                memory.link(key(command['head']),command['relation'],key(command['tail']));results.append({'operation':operation,'linked':True})
            elif operation=='forget':results.append({'operation':operation,'forgotten':memory.forget(key(command['key']))})
            else:raise ValueError('Unknown owner feedback operation')
        memory.save_new(a.output_checkpoint)
    response={'ok':True,'feedback':results,'steps':memory.steps,'explicit_buffer_bytes':memory.buffer_bytes(),
              'weights_before_sha256':before,'weights_after_sha256':hashlib.sha256(memory._weights.tobytes()).hexdigest()}
    if a.feedback:response['feedback_source_sha256']=hashlib.sha256(raw).hexdigest()
    if a.query is not None:
        decision=memory.decide(a.query);response['reason']=decision.reason;response['found']=decision.hit is not None
        if decision.hit:
            hit=decision.hit;response['surface']=hit.key.surface;response['revision']=hit.revision;response['method']=hit.method
            try:response['value']=hit.value.decode('utf8')
            except UnicodeError:response['value_base64']=base64.b64encode(hit.value).decode('ascii')
    print(json.dumps(response,ensure_ascii=True));return 0
if __name__=='__main__':raise SystemExit(main())
