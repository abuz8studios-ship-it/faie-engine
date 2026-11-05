import json,hashlib,pathlib,sys
import pyarrow.parquet as pq
d=pathlib.Path(r"E:\ABU\FAIE2\learning\heldout")
SUFFIX="\nThink it through, then give only the final integer answer in the final answer channel."
sources={}
for name,role in (("aime25","development"),("aime26","heldout")):
    raw=(d/"raw"/(name+".parquet")).read_bytes()
    rows=pq.read_table(d/"raw"/(name+".parquet")).to_pylist()
    cases=[]
    for i,r in enumerate(rows):
        ans=str(r["answer"]).strip()
        assert ans.isdigit(),(name,i,ans)
        cases.append({"id":f"{name}_{i:02d}","category":"math","prompt":r["problem"]+SUFFIX,"expected":str(int(ans)),"match":"exact"})
    (d/(name+".json")).write_text(json.dumps(cases,indent=1,ensure_ascii=False),encoding="utf-8")
    sources[name]={"role":role,"rows":len(cases),"sha256":hashlib.sha256(raw).hexdigest()}
(d/"sources.json").write_text(json.dumps(sources,indent=1),encoding="utf-8")
print(sources)