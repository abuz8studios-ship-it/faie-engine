import importlib.util, json, os, pathlib, time
root=pathlib.Path(r'E:\ABU\FAIE2'); spec=importlib.util.spec_from_file_location('pi',root/'bench/pi_row.py'); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
refs=json.loads((root/'engine/glm/gate_chains_ref.json').read_text(encoding='utf-8'));approved=json.loads((root/'bench/pi_chain_baseline.json').read_text())
rows=[]; sequences=[]
try:
 for guard in ('0','1'):
  os.environ['G2_CACHE_GUARD']='0';os.environ['G2_COND_WAIT']=guard;os.environ['G2_LOCK']='1';os.environ['G2_PIN']='0'
  start=time.perf_counter(); e=m.Eng("faie_glm2_cond_wait.exe"); row={'conditional_wait':guard,'startup_s':time.perf_counter()-start};print('READY',row,flush=True)
  try:
   got=[]
   for i,ref in enumerate(refs):
    o,_=e.run([(f'g{i}',ref['ids'])],16);got.append(str(o[f'g{i}']['toks']))
   row['chain_identical']=got==approved
   if not row['chain_identical']:raise RuntimeError('chain regression')
   s0=e.stat();tok=0;decode=0;wall=0;ttft=[];seq=[]
   for i,ref in enumerate(refs[1:]):
    o,w=e.run([(f'p{i}',ref['ids'])],128);v=o[f'p{i}'];n=len(v['toks']);tok+=n;decode+=v['ts'][-1]-v['ts'][0];wall+=w;ttft.append(v['ttft_ms']);seq.append(v['toks']);print('prompt',guard,i,'seconds',round(w,2),flush=True)
   s1=e.stat();row.update(decode_tps=(tok-4)/decode,e2e_tps=tok/wall,ttft_ms=ttft,promotions=s1[2]-s0[2],vram_hit_pct=100*(s1[0]-s0[0])/max(1,s1[0]+s1[1]-s0[0]-s0[1]));sequences.append(seq)
  finally:
   try:e.p.stdin.close()
   except OSError:pass
   try:e.p.wait(timeout=60)
   except Exception:e.p.kill();e.p.wait();row['forced_shutdown']=True
  rows.append(row);print(json.dumps(row),flush=True)
  (root/'bench/runs/conditional_screen_20261103.json').write_text(json.dumps({'rows':rows,'sequences':sequences},indent=2),encoding='utf-8')
 print('paired token sequences identical:',sequences[0]==sequences[1],flush=True)
finally:
 os.environ['G2_CACHE_GUARD']='0'
 os.environ['G2_COND_WAIT']='0'
 m.serve(False)
