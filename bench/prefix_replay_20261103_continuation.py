import json,time,urllib.request,pathlib
out=pathlib.Path(__file__).parent/'live_regression.json'
rows=[]
prompts=['Write a short Python function that checks whether a string is a palindrome, with one example.', 'Explain how a bicycle stays upright while moving.', 'اشرح باختصار لماذا تبدو السماء زرقاء باللغة العربية.']
def run(model,p,mode=None):
    body={'messages':[{'role':'user','content':p}],'max_tokens':400,'temperature':0,'chat_template_kwargs':{'enable_thinking':False}}
    if model: body['model']=model
    if mode: body['fn_decode']=mode
    t=time.perf_counter()
    req=urllib.request.Request('http://127.0.0.1:8310/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=180) as f:r=json.load(f)
    row={'requested_model':model,'mode':mode,'prompt':p,'wall_s':time.perf_counter()-t,'response':r}
    rows.append(row);out.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'model':r.get('model'),'mode':mode,'wall_s':row['wall_s'],'usage':r.get('usage'),'timings':r.get('timings')},ensure_ascii=False),flush=True)
    return r['choices'][0]['message'],r['usage']['completion_tokens']
run(None,'Reply with exactly: ready')
for model in ['qwen3.8-27b-faie2','qwen3.8-flash-next-faie2fn']:
    a=run(model,prompts[0]);run(model,prompts[1]);aa=run(model,prompts[0])
    print('ABA',model,a==aa,flush=True)
    run(model,prompts[2])
    if 'flash-next' in model:
        plain=run(model,prompts[0],'plain');run(model,prompts[1],'plain');spec=run(model,prompts[0],'spec')
        print('PARITY',a==plain==spec,flush=True)
