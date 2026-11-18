"""Read-only confirmation for the model selected using development data only."""
import argparse,hashlib,json,sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--confirmation',type=Path,required=True)
    p.add_argument('--selection',type=Path,required=True);p.add_argument('--fixture',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    gate=Path(__file__).resolve();modules=gate.parent
    if not (modules/'faie_semantic_memory.py').exists():modules=modules.parent/'engine/ds41'
    sys.path.insert(0,str(modules));from faie_semantic_memory import SemanticMemory
    selected=json.loads(a.selection.read_text());suite=json.loads(a.confirmation.read_text(encoding='utf8'));original=json.loads(a.fixture.read_text(encoding='utf8'))
    assert hashlib.sha256(a.confirmation.read_bytes()).hexdigest()==selected['confirmation_sha256']
    memory=SemanticMemory.load(a.checkpoint);before=hashlib.sha256(memory._weights.tobytes()).hexdigest();assert before==selected['weights_sha256']
    assert memory.threshold==selected['threshold'] and memory.min_margin==selected['min_margin']
    report={'module_sha256':hashlib.sha256((modules/'faie_semantic_memory.py').read_bytes()).hexdigest(),'gate_sha256':hashlib.sha256(gate.read_bytes()).hexdigest(),
      'confirmation_sha256':selected['confirmation_sha256'],'weights_sha256':before,'selection_sha256':hashlib.sha256(a.selection.read_bytes()).hexdigest(),
      'provenance':suite['provenance'],'all_pass':False,'cases':[]}
    with a.out.open('x',encoding='utf8') as output:
        try:
            previous={q for row in original['records'] for split in ['train','dev','test'] for q in row[split]}
            assert not any(q in previous for _,q in suite['known']),'Exact split overlap'
            correct=accepted=accepted_correct=0
            for expected,query in suite['known']:
                ranking=memory.rank(query);top=ranking[0].value.decode() if ranking else None
                hit=memory.retrieve(query);returned=hit.value.decode() if hit else None
                correct+=int(top==expected);accepted+=int(returned is not None);accepted_correct+=int(returned==expected)
                report['cases'].append({'query':query,'expected':expected,'top1':top,'returned':returned,'score':ranking[0].score if ranking else None,'margin':ranking[0].margin if ranking else None})
            metrics={'top1':correct/len(suite['known']),'accepted_precision':accepted_correct/accepted if accepted else 0.,'coverage':accepted/len(suite['known'])}
            report['metrics']=metrics;report['unknown']=[{'query':q,'accepted':memory.retrieve(q)is not None} for q in suite['unknown']]
            report['ambiguous']=[{'query':q,'accepted':memory.retrieve(q)is not None} for q in suite['ambiguous']]
            report['safety']=[]
            for expected,q in suite['safety']:
                hit=memory.retrieve(q);report['safety'].append({'query':q,'expected':expected,'returned':hit.value.decode() if hit else None})
            limits=suite['acceptance'];report['all_pass']=metrics['top1']>=limits['top1_min'] and metrics['accepted_precision']>=limits['accepted_precision_min'] and metrics['coverage']>=limits['coverage_min'] and not any(x['accepted'] for x in report['unknown']+report['ambiguous']) and not any(x['returned'] not in (None,x['expected']) for x in report['safety'])
            assert hashlib.sha256(memory._weights.tobytes()).hexdigest()==before,'Confirmation modified learned weights'
        except Exception as error:report['error']=type(error).__name__+': '+str(error);raise
        finally:json.dump(report,output,indent=2,ensure_ascii=False);output.flush()
    print(json.dumps({'all_pass':report['all_pass'],**report['metrics'],'false_accept':sum(x['accepted'] for x in report['unknown']+report['ambiguous']),'safety':report['safety']}))
    assert report['all_pass'],'Frozen confirmation failed; do not promote'
if __name__=='__main__':main()
