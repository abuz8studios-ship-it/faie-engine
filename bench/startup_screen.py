import importlib.util,json,os,pathlib,time
root=pathlib.Path(r'E:\ABU\FAIE2');spec=importlib.util.spec_from_file_location('pi',root/'bench/pi_row.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
refs=json.loads((root/'engine/glm/gate_chains_ref.json').read_text(encoding='utf-8'));approved=json.loads((root/'bench/pi_chain_baseline.json').read_text());rows=[]
try:
 for setting in ('0','1','1','0'):
  os.environ.update(G2_LOCK='1',G2_PIN='0',G2_CACHE_GUARD='0',G2_LOCK_COALESCE=setting)
  t=time.perf_counter();e=m.Eng('faie_glm2_lock_plan.exe');row={'coalesce':setting,'startup_s':time.perf_counter()-t};print('READY',row,flush=True)
  try:
   got=[]
   for i,ref in enumerate(refs):
    o,_=e.run([(f'g{i}',ref['ids'])],16);got.append(str(o[f'g{i}']['toks']))
   row['chain_identical']=got==approved
   if not row['chain_identical']:raise RuntimeError('chain regression')
   o,w=e.run([('speed',refs[1]['ids'])],128);v=o['speed'];row.update(ttft_ms=v['ttft_ms'],decode_tps=(len(v['toks'])-1)/(v['ts'][-1]-v['ts'][0]),e2e_tps=len(v['toks'])/w)
  finally:
   try:e.p.stdin.close()
   except OSError:pass
   try:e.p.wait(timeout=60)
   except Exception:e.p.kill();e.p.wait();row['forced_shutdown']=True
  rows.append(row);(root/'bench/runs/startup_screen_20261103.json').write_text(json.dumps(rows,indent=2),encoding='utf-8');print(json.dumps(row),flush=True)
finally:
 os.environ['G2_CACHE_GUARD']='0';os.environ['G2_LOCK_COALESCE']='0';m.serve(False)
