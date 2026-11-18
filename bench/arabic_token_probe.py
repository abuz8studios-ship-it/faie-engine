"""Original read-only tokenizer ablation. No model/weight/text files are changed."""
import argparse, hashlib, json, random, time, unicodedata, urllib.request
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--corpus',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    source=a.corpus.read_bytes();data=json.loads(source)
    verses=data['verses']
    sample=random.Random(314159).sample(verses,128)
    field=next(k for k in sample[0] if k.startswith('text_'))
    original='\n'.join(v[field] for v in sample)
    stripped=''.join(c for c in original if unicodedata.category(c)!='Mn' and c!='ـ')
    normalized=stripped.translate(str.maketrans({'أ':'ا','إ':'ا','آ':'ا','ٱ':'ا','ى':'ي'}))
    hypotheses={
      'primary':'Removing marks and optional letter folding reduces token count on the sampled text.',
      'no_inference':'This is not a semantics/quality, model weight, KV memory, energy or inference speed result.',
      'denominator':'Original token count divided by transformed token count, same verse sample/newline joins.',
      'repetition':'Two reversed-order runs, explicit tokenization-only endpoint; no generated tokens.',
      'historical_comparability':'Different/current tokenizer and sample; does not reproduce the old GLM 7.65/2.29 receipt.',
      'variants':['verbatim','marks_removed','marks_removed_letter_fold'],
      'seed':314159,'sample_size':128,
    }
    req=lambda body:urllib.request.Request('http://127.0.0.1:8315/tokenize',
         data=json.dumps(body,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    report={'hypotheses':hypotheses,'corpus_sha256':hashlib.sha256(source).hexdigest(),
            'corpus_path':str(a.corpus),'text_field':field,
            'selected_verse_ids':[v.get('verse_key',v.get('id')) for v in sample],
            'variants':{k:{'utf8_bytes':len(v.encode()),'words':len(v.split()),'sha256':hashlib.sha256(v.encode()).hexdigest()}
                        for k,v in [('verbatim',original),('marks_removed',stripped),('marks_removed_letter_fold',normalized)]},
            'runs':[],
            'meaning_collision_examples':[
                {'originals':['عِلْم','عَلَم'],'transformed':'علم','note':'Marks carry different readings; removal is not a reversible semantic encoding.'},
                {'originals':['على','علي'],'transformed':'علي','note':'Letter folding merges distinct surface forms.'}],
            'live_model':'deepseek-v4.1-flash','note':'Historical 3.34x remains a reported old result; source text stays untouched.'}
    variants={'verbatim':original,'marks_removed':stripped,'marks_removed_letter_fold':normalized}
    # Record hypotheses before sending any requests; use exclusive create.
    with a.out.open('x',encoding='utf8') as f:
        json.dump(report,f,ensure_ascii=False,indent=2);f.flush()
        for run,order in enumerate([list(variants),list(reversed(variants))],1):
            rows=[]
            for kind in order:
                started=time.monotonic()
                with opener.open(req({'content':variants[kind],'add_special':False}),timeout=30) as response:
                    result=json.load(response)
                count=len(result['tokens'])
                rows.append({'variant':kind,'tokens':count,'seconds':round(time.monotonic()-started,4)})
            baseline=next(r['tokens'] for r in rows if r['variant']=='verbatim')
            for row in rows:row['token_reduction_ratio']=baseline/row['tokens']
            report['runs'].append({'run':run,'rows':rows})
            f.seek(0);f.truncate();json.dump(report,f,ensure_ascii=False,indent=2);f.flush()
    print(json.dumps([{'run':r['run'],'rows':r['rows']} for r in report['runs']],ensure_ascii=False))

if __name__=='__main__':main()
