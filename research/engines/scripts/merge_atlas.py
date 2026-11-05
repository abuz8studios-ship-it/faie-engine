# Merge the Part 1 tables from group files A-D into one side-by-side table. No editing of values.
import re,glob,collections
rows=[];hdr=None
for f in ["A_datacenter.md","B_local_rivals.md","C_compilers_methods.md","D_hardware_hosted.md"]:
    n=0
    for l in open(f,encoding="utf-8"):
        if not l.startswith("|"): continue
        c=[x.strip() for x in l.strip().strip('|').split('|')]
        if len(c)<14 or set(c[0])<=set("-: "): continue
        if c[0].lower()=="engine": hdr=hdr or c; continue
        rows.append((f[0],c)); n+=1
    print(f,n)
seen=collections.OrderedDict()
for g,c in rows:
    k=re.sub(r'[\*`]','',c[0]).lower().split("(")[0].strip()
    seen.setdefault(k,[]).append((g,c))
print("rows",len(rows),"unique",len(seen))
print("dupes:",[k for k,v in seen.items() if len(v)>1])
out=["| Group | "+" | ".join(hdr)+" |","|"+"---|"*(len(hdr)+1)]
for k,v in seen.items():
    g="+".join(x[0] for x in v); c=v[0][1]+[""]*(len(hdr)-len(v[0][1]))
    out.append("| "+g+" | "+" | ".join(c[:len(hdr)])+" |")
open("ATLAS_TABLE.md","w",encoding="utf-8").write("\n".join(out)+"\n")
