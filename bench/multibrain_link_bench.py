import json,pathlib,time,urllib.request,importlib.util
root=pathlib.Path(r'E:\ABU\FAIE2');sp=importlib.util.spec_from_file_location('pi',root/'bench/pi_row.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);rows=[]
cases=[('qwen3.8-27b-faie2',None),('qwen3.8-flash-next-faie2fn',None),('qwen3.8-flash-next-faie2fn','plain')]
for model,mode in cases:
 for i,prompt in enumerate(m.SERVED_PROMPTS):
  body={'model':model,'messages':[{'role':'user','content':prompt}],'max_tokens':400,'chat_template_kwargs':{'enable_thinking':False}}
  if mode:body['fn_decode']=mode
  req=urllib.request.Request('http://127.0.0.1:8310/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'});t=time.perf_counter();r=json.load(urllib.request.urlopen(req,timeout=900));wall=time.perf_counter()-t
  baseline=json.loads((root/f'bench/runs/multibrain_{model}_{i}_20261103.json').read_text(encoding='utf-8'))
  same=r['choices'][0]['message'].get('content')==baseline['choices'][0]['message'].get('content') and r['usage']['completion_tokens']==baseline['usage']['completion_tokens']
  row={'model':model,'mode':mode or 'default','prompt':i,'wall_s':wall,'same_output':same,'usage':r['usage'],'timings':r.get('timings')};rows.append(row);print(json.dumps(row),flush=True)
  (root/f'bench/runs/placement_{model}_{mode or "default"}_{i}_20261103.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
  (root/'bench/runs/multibrain_link_speed_20261103.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
