"""Bounded FAIE harness evolution pilot; no weight or live-engine mutation.

The task family is scalar Python expressions. An AST interpreter scores results
without executing generated Python. Held-out examples never enter model context.
"""
import ast
import datetime
import hashlib
import json
import math
import operator
import pathlib
import random
import sqlite3
import statistics
import sys
import time
import urllib.request

MODEL = 'qwen3.8-27b-faie2'
BASE = 'Return only a Python expression in x implementing the requested function. No explanation or code fence.'
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
CMP = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
       ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}
CALLS = {'abs': abs, 'min': min, 'max': max}


def expression(source, x):
    if len(source) > 1000:
        raise ValueError('expression too long')
    tree = ast.parse(source.strip(), mode='eval')
    if len(list(ast.walk(tree))) > 100:
        raise ValueError('expression too complex')
    def visit(n):
        if isinstance(n, ast.Expression): return visit(n.body)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float, bool):
            if abs(n.value) > 1e9: raise ValueError('constant too large')
            return n.value
        if isinstance(n, ast.Name) and n.id == 'x': return x
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            result = OPS[type(n.op)](visit(n.left), visit(n.right))
            if not math.isfinite(result) or abs(result) > 1e18: raise ValueError('result bounds')
            return result
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd, ast.Not)):
            v = visit(n.operand)
            return -v if isinstance(n.op, ast.USub) else (+v if isinstance(n.op, ast.UAdd) else not v)
        if isinstance(n, ast.IfExp): return visit(n.body if visit(n.test) else n.orelse)
        if isinstance(n, ast.Compare):
            v = visit(n.left)
            for op, rhs in zip(n.ops, n.comparators):
                w = visit(rhs)
                if type(op) not in CMP or not CMP[type(op)](v, w): return False
                v = w
            return True
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in CALLS and not n.keywords and 1 <= len(n.args) <= 8:
            return CALLS[n.func.id](*(visit(a) for a in n.args))
        raise ValueError('unsupported syntax: ' + type(n).__name__)
    return visit(tree)


def tasks():
    # Splits contain different functions; examples and reference functions remain local.
    specs = [
        ('evolve','clamp','Clamp integer x to the inclusive interval [-7, 12].',lambda x: max(-7,min(12,x))),
        ('evolve','ceil','Round integer x divided by 7 toward positive infinity.',lambda x: math.ceil(x/7)),
        ('validation','sign','Return -1, 0, or 1 according to the sign of integer x.',lambda x: (x>0)-(x<0)),
        ('validation','distance','Return the distance of integer x from the nearest multiple of 8.',lambda x: min(x%8,8-x%8)),
        ('heldout','round','Round integer x to the nearest multiple of 10; ties go toward positive infinity.',lambda x: ((x+5)//10)*10),
        ('heldout','wrap','Wrap integer x into [-9, 9] using period 19.',lambda x: (x+9)%19-9),
    ]
    rng = random.Random(731)
    return [dict(split=s,id=i,prompt=p,cases=[(x,f(x)) for x in list(range(-25,26))+[rng.randint(-10000,10000) for _ in range(100)]]) for s,i,p,f in specs]


def ask(prompt, system):
    body={'model':MODEL,'messages':[{'role':'system','content':system},{'role':'user','content':prompt}],
          'temperature':0,'max_tokens':256,'chat_template_kwargs':{'enable_thinking':False}}
    req=urllib.request.Request('http://127.0.0.1:8310/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    start=time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as f: r=json.load(f)
    if r.get('model') != MODEL: raise RuntimeError('unexpected model')
    return r, time.perf_counter()-start


def score(source, task):
    try:
        passed=sum(expression(source,x)==expected for x,expected in task['cases'])
        return passed/len(task['cases']), None
    except (ValueError,SyntaxError,TypeError,ZeroDivisionError,OverflowError,RecursionError) as exc:
        return 0.0, str(exc)


def digest(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def eligible(baseline, candidate, noise):
    # Every task must preserve quality; mean improvement must clear the pi floor.
    if set(baseline) != set(candidate) or not baseline: return False
    gains=[candidate[k]-baseline[k] for k in baseline]
    return min(gains)>=-noise and statistics.mean(gains)>=max(0.0314159,noise)


def main(root):
    root=pathlib.Path(root);root.mkdir(parents=True,exist_ok=True)
    pointer=root/'champion.json'
    incumbent=json.loads(pointer.read_text(encoding='utf-8'))['prompt'] if pointer.exists() else BASE
    run=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    db=sqlite3.connect(root/'episodes.sqlite3')
    db.execute('CREATE TABLE IF NOT EXISTS episodes (id TEXT PRIMARY KEY, run TEXT, split TEXT, task TEXT, harness TEXT, verified INTEGER, payload TEXT)')
    db.execute('CREATE TABLE IF NOT EXISTS versions (id TEXT PRIMARY KEY, prompt TEXT)')
    records=[]
    def save(row):
        raw=json.dumps(row,ensure_ascii=False,sort_keys=True)
        db.execute('INSERT OR IGNORE INTO episodes VALUES (?,?,?,?,?,?,?)',(digest(row),run,row['split'],row['task'],row['harness'],int(row['score']==1),raw));db.commit()
        records.append(row)
        (root/f'{run}.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    def evaluate(prompt, split, repeat=0):
        hid=digest(prompt)
        db.execute('INSERT OR IGNORE INTO versions VALUES (?,?)',(hid,prompt));db.commit()
        result={}
        for task in tasks():
            if task['split']!=split: continue
            response,wall=ask(task['prompt'],prompt)
            content=response['choices'][0]['message'].get('content') or ''
            value,error=score(content,task)
            row=dict(run=run,split=split,task=task['id'],harness=hid,repeat=repeat,score=value,error=error,
                     wall_s=wall,response=response,evaluator_sha256=digest(task),source_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest())
            save(row);result[task['id']]=value
            print(json.dumps({k:row[k] for k in ['split','task','repeat','score','wall_s']}),flush=True)
        return result
    train=evaluate(incumbent,'evolve')
    # Retrieve verified evolving experiences only; validation/heldout are never proposer input.
    memory=[json.loads(r[0]) for r in db.execute("SELECT payload FROM episodes WHERE split='evolve' AND verified=1 ORDER BY rowid DESC LIMIT 4")]
    evidence=[dict(task=r['task'],score=r['score']) for r in memory]
    proposal,_=ask('Improve this general instruction for scalar-expression coding. Return only the revised instruction, at most 800 characters. Do not mention particular tasks, values, or answers. Current instruction: '+incumbent+' Scores: '+json.dumps(train)+' Verified prior experience: '+json.dumps(evidence), 'You propose one general prompt edit. The evaluator and authorization rules cannot be changed.')
    candidate=proposal['choices'][0]['message'].get('content') or ''
    screened=bool(candidate.strip()) and len(candidate)<=800 and not any(ch.isdigit() for ch in candidate)
    candidate=BASE+'\n'+candidate if screened else incumbent
    (root/f'{run}.candidate.json').write_text(json.dumps({'response':proposal,'prompt':candidate},ensure_ascii=False,indent=2),encoding='utf-8')
    b1=evaluate(incumbent,'validation');b2=evaluate(incumbent,'validation',1)
    c=evaluate(candidate,'validation')
    noise=max(abs(b1[k]-b2[k]) for k in b1)
    validation=eligible(b1,c,noise)
    # A single use audit; a failed candidate cannot train against these scores.
    bh=evaluate(incumbent,'heldout');ch=evaluate(candidate,'heldout')
    heldout=all(ch[k]>=bh[k]-noise for k in bh)
    br=[r for r in records if r['split']=='validation' and r['harness']==digest(incumbent)]
    cr=[r for r in records if r['split']=='validation' and r['harness']==digest(candidate)]
    latency_ok=statistics.mean(r['wall_s'] for r in cr)<=max(r['wall_s'] for r in br)
    cost_ok=statistics.mean(r['response']['usage']['total_tokens'] for r in cr)<=statistics.mean(r['response']['usage']['total_tokens'] for r in br)*(1+statistics.mean(c[k]-b1[k] for k in b1))
    promoted=screened and validation and heldout and latency_ok and cost_ok
    chosen=candidate if promoted else incumbent
    report=dict(run=run,promoted=promoted,validation_pass=validation,heldout_nonregression=heldout,noise=noise,
                baseline=b1,candidate=c,heldout_baseline=bh,heldout_candidate=ch,champion=digest(chosen),screened=screened,latency_ok=latency_ok,cost_ok=cost_ok,
                scope='scalar-expression harness pilot only; no engine pi win, weight learning, vision, or general coding claim')
    # Promotion is a versioned pointer for this pilot only; live serving is never changed.
    if not pointer.exists() or promoted:
        temp=root/f'{run}.pointer.tmp';temp.write_text(json.dumps({'version':digest(chosen),'prompt':chosen,'report':run}),encoding='utf-8');temp.replace(pointer)
    (root/f'{run}.report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)
    db.close()


if __name__=='__main__': main(sys.argv[1])
