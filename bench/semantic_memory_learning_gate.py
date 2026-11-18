"""Frozen supervised retrieval evaluation; no held-out learning or tuning."""
import argparse,hashlib,json,random,sys,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fixture',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--development-only',action='store_true')
    p.add_argument('--features',type=int);p.add_argument('--dimensions',type=int);p.add_argument('--epochs',type=int)
    p.add_argument('--no-observed-mask',action='store_true');p.add_argument('--no-affixes',action='store_true');a=p.parse_args()
    here=Path(__file__).resolve();modules=here.parent
    if not (modules/'faie_semantic_memory.py').exists():modules=modules.parent/'engine/ds41'
    sys.path.insert(0,str(modules));from faie_semantic_memory import SemanticMemory
    from faie_memory_arena import MemoryKey
    fixture=json.loads(a.fixture.read_text(encoding='utf8'));train=fixture['training'];rows=fixture['records']
    for name in ['features','dimensions','epochs']:
        if getattr(a,name)is not None:train[name]=getattr(a,name)
    keys=[MemoryKey('controlled-concept',r['root'],r['pattern'],r['sense'],r['surface']) for r in rows]
    memory=SemanticMemory(capacity=16,edge_capacity=32,features=train['features'],dimensions=train['dimensions'],learning_rate=train['learning_rate'],observed_only=not a.no_observed_mask,english_affixes=not a.no_affixes)
    for row,key in zip(rows,keys):memory.remember(key,row['id'].encode())
    report={'fixture_sha256':hashlib.sha256(a.fixture.read_bytes()).hexdigest(),
      'module_sha256':hashlib.sha256((modules/'faie_semantic_memory.py').read_bytes()).hexdigest(),
      'gate_sha256':hashlib.sha256(here.read_bytes()).hexdigest(),'fixture_provenance':fixture['provenance'],
      'encoder_config':memory._config(),
      'explicit_buffer_bytes':memory.buffer_bytes(),'all_pass':False,'full_model_learning':False}
    def evaluate(split,admit):
        details=[];correct=accepted=correct_accepted=0
        for row in rows:
            for query in row[split]:
                rank=memory.rank(query);top=rank[0];good=top.value.decode()==row['id'];correct+=int(good)
                hit=memory.retrieve(query) if admit else None
                accepted+=int(hit is not None);correct_accepted+=int(hit is not None and hit.value.decode()==row['id'])
                details.append({'query':query,'expected':row['id'],'top1':top.value.decode(),'score':top.score,'margin':top.margin,'accepted':hit is not None})
        return {'top1':correct/len(details),'accepted_precision':correct_accepted/accepted if accepted else 0.,'coverage':accepted/len(details),'cases':details}
    with a.out.open('x',encoding='utf8') as output:
        try:
            report['untrained_test' if not a.development_only else 'untrained_dev']=evaluate('test' if not a.development_only else 'dev',False)
            initial_hash=hashlib.sha256(memory._weights.tobytes()).hexdigest();rng=random.Random(train['seed']);losses=[];updates=0
            examples=[(i,q) for i,row in enumerate(rows) for q in row['train']]
            started=time.perf_counter()
            for epoch in range(train['epochs']):
                rng.shuffle(examples);loss=0.
                for i,query in examples:
                    for negative in [i^1,rng.choice([j for j in range(len(rows)) if j!=i])]:
                        result=memory.learn(query,keys[i],keys[negative],train['margin']);loss+=result.loss;updates+=int(result.updated)
                losses.append(loss)
                if epoch%10==0:print(json.dumps({'epoch':epoch,'loss':loss}),flush=True)
            report['training']={'epochs':train['epochs'],'steps':memory.steps,'updates':updates,'loss_by_epoch':losses,'wall_seconds':time.perf_counter()-started,'initial_weights_sha256':initial_hash,'learned_weights_sha256':hashlib.sha256(memory._weights.tobytes()).hexdigest()}
            # Calibrate only on development known/OOD examples. The held-out
            # examples are never part of gradients or threshold selection.
            dev=[]
            for row in rows:
                for query in row['dev']:
                    top=memory.rank(query)[0];dev.append((top.score,top.margin,top.value.decode()==row['id']))
            unknown=[memory.rank(q)[0] for q in fixture['dev_unknown']]
            choices=[]
            for threshold in [x/100 for x in range(30,91,5)]:
                for margin in [x/100 for x in range(0,31,2)]:
                    admitted=[good for score,gap,good in dev if score>=threshold and gap>=margin]
                    false=sum(x.score>=threshold and x.margin>=margin for x in unknown)
                    if admitted and all(admitted) and not false:choices.append((len(admitted),threshold,margin))
            if not choices:raise AssertionError('No development-calibrated admission policy')
            _,memory.threshold,memory.min_margin=max(choices)
            report['calibration']={'threshold':memory.threshold,'min_margin':memory.min_margin,'data':'development only'}
            report['development']=evaluate('dev',True)
            if a.development_only:
                report['heldout_evaluated']=False;report['all_pass']=True;memory.save_new(a.checkpoint)
                print(json.dumps({'development_only':True,'dev_top1':report['development']['top1'],'dev_coverage':report['development']['coverage'],'dev_precision':report['development']['accepted_precision']}));return
            frozen=hashlib.sha256(memory._weights.tobytes()).hexdigest()
            report['learned_test']=evaluate('test',True)
            report['unknown_test']=[{'query':q,'accepted':memory.retrieve(q)is not None} for q in fixture['test_unknown']]
            report['ambiguous']=[{'query':q,'accepted':memory.retrieve(q)is not None} for q in fixture['ambiguous']]
            report['hard_safety']=[]
            for case in fixture['hard_safety']:
                hit=memory.retrieve(case['query']);report['hard_safety'].append({'query':case['query'],'expected':case['expected'],'returned':hit.value.decode() if hit else None})
            assert hashlib.sha256(memory._weights.tobytes()).hexdigest()==frozen,'Evaluation changed model weights'
            limits=fixture['acceptance'];result=report['learned_test']
            report['accepted']=result['top1']>=limits['heldout_top1_min'] and result['top1']-report['untrained_test']['top1']>=limits['top1_gain_min'] and result['accepted_precision']>=limits['accepted_precision_min'] and result['coverage']>=limits['known_coverage_min'] and not any(x['accepted'] for x in report['unknown_test']+report['ambiguous']) and not any(x['returned'] not in (None,x['expected']) for x in report['hard_safety'])
            memory.save_new(a.checkpoint);restored=SemanticMemory.load(a.checkpoint)
            for row in rows:
                for q in row['test']:assert memory.rank(q)==restored.rank(q) and memory.retrieve(q)==restored.retrieve(q)
            report['checkpoint']=str(a.checkpoint);report['checkpoint_roundtrip']=True
            report['all_pass']=report['accepted']
        except Exception as error:report['error']=type(error).__name__+': '+str(error);raise
        finally:json.dump(report,output,indent=2,ensure_ascii=False);output.flush()
    print(json.dumps({'all_pass':report['all_pass'],'untrained_top1':report['untrained_test']['top1'],'learned_top1':report['learned_test']['top1'],'precision':report['learned_test']['accepted_precision'],'coverage':report['learned_test']['coverage'],'calibration':report['calibration']}))
    assert report['all_pass'],'Frozen semantic acceptance failed; do not promote'
if __name__=='__main__':main()
