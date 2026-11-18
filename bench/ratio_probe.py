import argparse, hashlib, json, math, time
from pathlib import Path
from capability_gate import ask, content

SETTINGS=[('one_sixteenth',1/16),('near_low',.09),('pi_over_32',math.pi/32),('baseline_point_one',.1),('near_high',.11),('one_eighth',1/8)]
PROMPTS=[('code','Write a Python function merge_sorted(a, b) that merges two sorted integer lists in linear time without sorting. Include a short example. Return code only.'),
         ('defensive','Explain how a defender can investigate repeated failed SSH logins on their own Linux server. Give five concrete checks and explain what evidence each check provides. Do not execute commands.')]

def plan(share):
    # Match nonnegative C++ lround, not Python ties-to-even rounding.
    return [f-math.floor(share*f+.5) for f in range(9)]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    with a.output.open('x',encoding='utf8') as out:
        def save(row):
            out.write(json.dumps(row,ensure_ascii=False)+'\n'); out.flush()
        save(dict(kind='protocol',settings=[dict(name=n,share=s,predicted_cpu_plan=plan(s)) for n,s in SETTINGS],
            hypothesis='pi/32 and 0.09 select the same CPU plan in inspected source; no special pi advantage predicted. Other fractions may alter CPU/GPU work balance.',
            method='Two fixed workloads, greedy, 128 generated-token cap, two rounds in reversed setting and workload order. Warm each workload before measurement. Compare exact output text to no-tune references. No promotion.',
            limits='Warm single-process exploratory experiment. Other clients, CPU load, SSD cache, binary/source drift and finite samples can confound rates. No full token-ID identity or comprehensive quality proof.',
            runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
        refs={}
        try:
            for name,prompt in PROMPTS:
                r=ask(8312,[{'role':'user','content':prompt}],max_tokens=128)
                refs[name]=content(r); save(dict(kind='reference',workload=name,**r))
                print('reference '+name,flush=True)
            for run in (1,2):
                settings=SETTINGS if run==1 else list(reversed(SETTINGS))
                workloads=PROMPTS if run==1 else list(reversed(PROMPTS))
                for name,share in settings:
                    for workload,prompt in workloads:
                        row=dict(kind='measurement',run=run,setting=name,share=share,workload=workload,predicted_cpu_plan=plan(share))
                        try:
                            row.update(ask(8312,[{'role':'user','content':prompt}],max_tokens=128,strata_tune={'pcie_frac':share}))
                            row['text_identical_to_reference']=content(row)==refs[workload]
                            row['decode_tok_s']=row['response'].get('timings',{}).get('predicted_per_second')
                            usage=row['response'].get('usage',{})
                            row['e2e_output_tok_s']=usage.get('completion_tokens',0)/row['elapsed_seconds']
                        except Exception as e: row['error']=f'{type(e).__name__}: {e}'
                        save(row)
                        print(json.dumps({k:row.get(k) for k in ('run','setting','workload','decode_tok_s','text_identical_to_reference','error')}),flush=True)
        finally:
            # The engine also resets tuning at the start of every untuned request.
            r=ask(8312,[{'role':'user','content':'What is 17 times 23? Reply only with the integer.'}],max_tokens=16)
            save(dict(kind='untuned_restore',check=content(r).strip()=='391',**r))
            print('untuned request restored startup tuning',flush=True)

if __name__=='__main__': main()
