"""Isolate learned weights from lexical overlap and feature-exposure state."""
import argparse,hashlib,json,sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--learning-receipt',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    gate=Path(__file__).resolve();modules=gate.parent
    if not (modules/'faie_semantic_memory.py').exists():modules=modules.parent/'engine/ds41'
    sys.path.insert(0,str(modules));from faie_semantic_memory import SemanticMemory
    from faie_memory_arena import MemoryKey
    trained=SemanticMemory.load(a.checkpoint);fixed=SemanticMemory(**trained._config())
    fixture=json.loads(a.fixture.read_text(encoding='utf8'));learning=json.loads(a.learning_receipt.read_text(encoding='utf8'))
    for r in fixture['records']:fixed.remember(MemoryKey('controlled-concept',r['root'],r['pattern'],r['sense'],r['surface']),r['id'].encode())
    assert hashlib.sha256(fixed._weights.tobytes()).hexdigest()==learning['training']['initial_weights_sha256']
    fixed._seen[:]=trained._seen;fixed._support[:]=trained._support;fixed._operator_support[:]=trained._operator_support;fixed.steps=trained.steps
    assert fixed.buffer_bytes()==trained.buffer_bytes()
    correct=[0,0,0];cases=[]
    anchors=[(r['id'],dict(trained._sparse(r['surface'],MemoryKey('controlled-concept',r['root'],r['pattern'],r['sense'],r['surface'])))) for r in fixture['records']]
    for r in fixture['records']:
        for q in r['test']:
            before=fixed.rank(q);after=trained.rank(q);sparse=dict(trained._sparse(q))
            lexical=max(anchors,key=lambda item:sum(value*item[1].get(row,0.) for row,value in sparse.items()))[0]
            result=[before[0].value.decode() if before else None,after[0].value.decode() if after else None,lexical]
            for i,value in enumerate(result):correct[i]+=int(value==r['id'])
            cases.append({'query':q,'expected':r['id'],'frozen_weights_same_exposure':result[0],'learned_weights':result[1],'lexical_features':result[2]})
    metrics={name:correct[i]/len(cases) for i,name in enumerate(['frozen_weights_same_exposure','learned_weights','lexical_features'])}
    accepted=metrics['learned_weights']-metrics['frozen_weights_same_exposure']>=.2 and metrics['learned_weights']>=metrics['lexical_features']
    report={'all_pass':accepted,'metrics':metrics,'same_explicit_bytes':trained.buffer_bytes(),'cases':cases,
      'module_sha256':hashlib.sha256((modules/'faie_semantic_memory.py').read_bytes()).hexdigest(),'gate_sha256':hashlib.sha256(gate.read_bytes()).hexdigest(),
      'scope':'Same fixed facts and observed-feature/operator evidence; only encoder weights differ. Self-authored within-concept paraphrase fixture.'}
    with a.out.open('x',encoding='utf8') as f:json.dump(report,f,indent=2,ensure_ascii=False)
    print(json.dumps({'all_pass':accepted,'metrics':metrics}));assert accepted,'Learning did not beat the frozen/lexical controls'
if __name__=='__main__':main()
