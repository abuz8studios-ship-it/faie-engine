# Census: which engines/formats people publish for top models on Hugging Face. Public API only.
import json, urllib.request, urllib.parse, collections, time, os
Q=["Qwen3.8-27B","Qwen3.8-Flash-Next","Flash-Next","GLM-5.3-Flash","GLM-5.3","DeepSeek-V4.1-Flash","DeepSeek-V4-Flash","MiniMax-M3"]
KEYS=["gguf","mlx","exl3","exl2","vllm","sglang","transformers","safetensors","onnx","openvino","tensorrt","nvfp4","mxfp4","dflash","eagle","strata","maya","gptq","awq","compressed-tensors","llama.cpp"]
rows=[]; count=collections.Counter()
for q in Q:
    u="https://huggingface.co/api/models?"+urllib.parse.urlencode({"search":q,"sort":"downloads","direction":-1,"limit":100})
    req=urllib.request.Request(u,headers={"User-Agent":"engine-census"})
    data=json.load(urllib.request.urlopen(req,timeout=25))
    for m in data:
        tags=[t.lower() for t in m.get("tags",[])]; mid=m["id"].lower()
        hit=[k for k in KEYS if k in mid or any(k in t for t in tags)]
        for k in hit: count[k]+=m.get("downloads",0) or 0
        rows.append((m.get("downloads",0),m.get("likes",0),m["id"],m.get("library_name",""),",".join(hit),q))
    time.sleep(1)
rows=sorted(set(rows),reverse=True)
d=os.path.dirname(__file__)+"/.."
open(d+"/census_hf_raw.tsv","w",encoding="utf-8").write("\n".join("\t".join(map(str,r)) for r in rows))
print(len(rows),"repos"); print(count.most_common()); print(*["\t".join(map(str,r[:5])) for r in rows[:15]],sep="\n")
