import json,urllib.request
op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
P=json.load(open(r"E:\ABU\FAIE2\flashnext\hop_20261028\spec_ship.json"))
print("oct28 categories:",{k:[ (r["mode"],r["tok_s"]) for r in v["rows"]] for k,v in P["categories"].items()})
prompt="Write a complete Python module implementing an LRU cache class, a thread-safe wrapper, and pytest tests for both."
for mode in ("default","default","plain","plain"):
    b={"model":"qwen3.8-flash-next-faie2fn","messages":[{"role":"user","content":prompt}],"max_tokens":300,"temperature":0,"chat_template_kwargs":{"enable_thinking":False}}
    if mode=="plain":b["fn_decode"]="plain"
    r=json.load(op.open(urllib.request.Request("http://127.0.0.1:8310/v1/chat/completions",data=json.dumps(b).encode(),headers={"Content-Type":"application/json","X-FAIE-No-Journal":"1"}),timeout=120))
    t=r.get("timings") or {}
    print(mode,r["usage"]["completion_tokens"],t.get("predicted_per_second"))