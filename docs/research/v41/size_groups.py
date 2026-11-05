import json,collections,re,struct
base='G:/Models/DeepSeek-V4.1-Flash-1017/'
wm=json.load(open(base+'model.safetensors.index.json'))['weight_map']
grp=collections.Counter(); dt=collections.defaultdict(collections.Counter); names=collections.defaultdict(list)
for fn in sorted(set(wm.values())):
    with open(base+fn,'rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]; h=json.loads(f.read(n))
    for k,v in h.items():
        if k=='__metadata__': continue
        s=v['data_offsets'][1]-v['data_offsets'][0]
        k2=re.sub(r'\.\d+(?=\.|$)','.N',k)
        if re.search(r'experts\.N\.',k2) and 'shared' not in k2: g='routed_experts'
        elif 'engram' in k2: g='engram'
        elif 'shared_expert' in k2: g='shared_experts'
        elif 'embed' in k2 or 'lm_head' in k2: g='embed/head'
        elif 'visual' in k2 or 'vision' in k2: g='vision'
        elif re.search(r'mtp|nextn|dspark',k2): g='mtp/dspark'
        elif 'attn' in k2: g='attention'
        else: g='other'
        grp[g]+=s; dt[g][v['dtype']]+=s
        if len(names[g])<4: names[g].append(k2)
tot=sum(grp.values())
for g,s in grp.most_common(): print(f'{g:15s} {s/2**30:8.2f} GiB  {dict((a,round(b/2**30,1)) for a,b in dt[g].items())} e.g. {names[g][:2]}')
print('total GiB',round(tot/2**30,2))
