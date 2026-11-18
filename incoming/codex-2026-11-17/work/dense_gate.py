from activate_dense import api
import json
import time
from pathlib import Path

root=Path(__file__).resolve().parents[1]
out=root/"outputs/dense_gate.json"
rows=[]
try:
    for model in ("qwen3-1.7b-base","qwen3-4b-base"):
        for prompt,expected in (("The capital of France is","Paris"),("The capital of Japan is","Tokyo")):
            start=time.perf_counter()
            result=api(8310,"/v1/completions",dict(model=model,prompt=prompt,max_tokens=8,temperature=0),timeout=700)
            health=api(8350,"/health")
            assert health["active_model"]==model and sum(m["loaded"] for m in health["models"])==1
            row=dict(model=model,prompt=prompt,expected=expected,answer=result["choices"][0]["text"],
                     elapsed_s=time.perf_counter()-start,usage=result["usage"],resident=health["active_model"])
            row["pass"]=expected.lower() in row["answer"].lower()
            rows.append(row)
            out.write_text(json.dumps(rows,indent=2))
            print(json.dumps(row),flush=True)
finally:
    result=api(8310,"/v1/chat/completions",dict(model="deepseek-v4.1-flash",messages=[dict(role="user",content="Return only 17 times 23.")],max_tokens=20,temperature=0,reasoning_effort="none",chat_template_kwargs=dict(enable_thinking=False)),timeout=700)
    print("Restored",api(8350,"/health")["active_model"],result["choices"][0]["message"]["content"],flush=True)
