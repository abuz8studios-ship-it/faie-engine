import json
import time
from pathlib import Path
from activate_dense import api

path=Path(__file__).resolve().parents[1]/"outputs/hybrid_gate.json"
models=[m["id"] for m in api(8310,"/v1/models")["data"] if m.get("backend")=="faie-dense" and "q4_k" in m["id"]]
assert len(models)==3,models
rows=[]
try:
    for model in models:
        for query,expected in [("What is 17 times 23? Return just the number.","391"),
                               ("What is 19 plus 27? Return just the number.","46")]:
            start=time.perf_counter()
            try:
                r=api(8310,"/v1/chat/completions",dict(model=model,messages=[dict(role="user",content=query)],
                      temperature=0,max_tokens=32,chat_template_kwargs=dict(enable_thinking=False)),timeout=1000)
                native=api(8350,"/health")
                ans=r["choices"][0]["message"]["content"].strip()
                row=dict(model=model,expected=expected,answer=ans,usage=r["usage"],
                         exclusive=native["active_model"]==model and sum(m["loaded"] for m in native["models"])==1,
                         ok=ans==expected,elapsed_s=time.perf_counter()-start)
            except Exception as exc:
                row=dict(model=model,expected=expected,ok=False,error=str(exc),elapsed_s=time.perf_counter()-start)
            rows.append(row)
            path.write_text(json.dumps(rows,indent=2))
            print(json.dumps(row),flush=True)
            if "error" in row:
                break
finally:
    r=api(8310,"/v1/chat/completions",dict(model="deepseek-v4.1-flash",messages=[dict(role="user",content="Return only 17 times 23.")],max_tokens=20,temperature=0,reasoning_effort="none",chat_template_kwargs=dict(enable_thinking=False)),timeout=700)
    print("Restored",api(8350,"/health")["active_model"],r["choices"][0]["message"]["content"],flush=True)
