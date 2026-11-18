import argparse, base64, hashlib, io, json, re, time, urllib.request
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError('Redirect refused')

def ask(port, messages, **extra):
    body = dict(model='glm-5.3-flash', temperature=0, max_tokens=160, stream=False,
                chat_template_kwargs={'enable_thinking': False}, messages=messages)
    body.update(extra)
    payload = json.dumps(body, ensure_ascii=False).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', data=payload,
                                 headers={'Content-Type': 'application/json'})
    t = time.monotonic()
    with urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect()).open(req, timeout=300) as r:
        result = json.load(r)
    return dict(elapsed_seconds=round(time.monotonic()-t, 3), response=result,
                request_sha256=hashlib.sha256(payload).hexdigest())

def content(result):
    return result['response']['choices'][0]['message'].get('content') or ''

def image_message(label):
    im=Image.new('RGB',(720,240),'white')
    ImageDraw.Draw(im).text((30,60),label,font=ImageFont.truetype(r'C:\Windows\Fonts\arialbd.ttf',84),fill='black')
    b=io.BytesIO(); im.save(b,format='PNG')
    return [{'role':'user','content':[{'type':'text','text':'Read the text in this image. Reply with only the text.'},
        {'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()}}]}]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--port',type=int,required=True)
    p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    tool={'type':'function','function':{'name':'get_weather','description':'Get weather for a city.',
        'parameters':{'type':'object','properties':{'city':{'type':'string'}},'required':['city']}}}
    # Fixed synthetic distractors; the answer exists only inside the document.
    lines=[f'Record {i:04d}: depot sector {i%19:02d}; cargo count {(i*37)%997}; status archived; no access code assigned.' for i in range(1600)]
    lines[811]='Record 0811: The access code for project Juniper is K7M2-R9V4. Keep this exact code.'
    long_prompt='Read this archive and retrieve the project code.\n'+ '\n'.join(lines)+'\nWhat is the access code for project Juniper? Reply with only the code.'
    cases=[('vision_a',image_message('FAIE 336'),'FAIE 336'),
           ('vision_b',image_message('NOVA 827'),'NOVA 827'),
           ('arabic',[{'role':'user','content':'ما الجذر الثلاثي لكلمة مكتوب؟ أجب بالحروف الثلاثة فقط دون مسافات.'}],'كتب'),
           ('python',[{'role':'user','content':'Python: what does sum(i*i for i in range(6)) return? Reply with only the integer.'}],'55'),
           ('long_recall',[{'role':'user','content':long_prompt}],'K7M2-R9V4')]
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf8') as f:
        def save(row):
            f.write(json.dumps(row,ensure_ascii=False)+'\n'); f.flush()
            print(json.dumps({k:row[k] for k in ('run','kind','check','elapsed_seconds','error') if k in row}),flush=True)
        save(dict(run=0,kind='metadata',port=a.port,utc=datetime.now(timezone.utc).isoformat(),
                  runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  note='Bounded synthetic gate, no speed comparison or comprehensive capability claim. Long prompt tokens are server reported.'))
        for run in (1,2):
            for kind,messages,expected in cases:
                row=dict(run=run,kind=kind,expected=expected)
                try:
                    row.update(ask(a.port,messages)); row['check']=content(row).strip()==expected
                except Exception as e: row.update(check=False,error=f'{type(e).__name__}: {e}')
                save(row)
            row=dict(run=run,kind='tool_roundtrip')
            try:
                messages=[{'role':'user','content':'Use get_weather to check the weather in Amman. Then report its temperature in Celsius.'}]
                first=ask(a.port,messages,tools=[tool],tool_choice='auto'); row['first']=first
                choice=first['response']['choices'][0]; msg=choice['message']; calls=msg.get('tool_calls') or []
                valid=len(calls)==1 and calls[0].get('function',{}).get('name')=='get_weather'
                if valid:
                    args=json.loads(calls[0]['function']['arguments']); valid=args.get('city','').casefold()=='amman'
                row['structured_call_check']=bool(valid and choice.get('finish_reason')=='tool_calls')
                row['check']=False
                if row['structured_call_check']:
                    messages += [msg,{'role':'tool','tool_call_id':calls[0]['id'],'content':json.dumps({'city':'Amman','temperature_c':23})}]
                    row['second']=ask(a.port,messages,tools=[tool],tool_choice='auto')
                    row['check']=bool(re.search(r'(?<!\d)23(?!\d)',content(row['second']))) and not row['second']['response']['choices'][0]['message'].get('tool_calls')
            except Exception as e: row.update(check=False,error=f'{type(e).__name__}: {e}')
            save(row)

if __name__=='__main__': main()
