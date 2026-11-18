"""Real child-process semantic recall/feedback/checkpoint lifecycle."""
import argparse,hashlib,json,os,subprocess,sys,tempfile
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--scratch-directory',type=Path,required=True);a=p.parse_args()
    here=Path(__file__).resolve();tools=here.parent
    if not (tools/'faie_memory.py').exists():tools=tools.parent/'tools'
    folder=Path(tempfile.mkdtemp(prefix='semantic_cli_',dir=a.scratch_directory.resolve()));new=folder/'updated'
    query='owner meeting location';namespace='owner-test'
    sys.path.insert(0,str(tools));engine=tools.parent/'engine/ds41'
    if engine.is_dir():sys.path.insert(0,str(engine))
    from faie_semantic_memory import SemanticMemory
    memory=SemanticMemory.load(a.checkpoint)
    records=[memory._record(i) for i in range(memory.capacity) if memory._record(i)]
    def encoded_key(key):return {n:getattr(key,n) for n in ['namespace','root','pattern','sense','surface']}
    commands=[{'operation':'remember','key':{'namespace':namespace,'surface':query},'value':'Room5'},
              {'operation':'learn','query':'new alias zqxjv','positive':encoded_key(records[0][0]),'negative':encoded_key(records[1][0]),'margin':1.9}]
    for command in commands:command.update(owner_approved=True,source='Controlled CLI gate, not personal data')
    feedback=folder/'feedback.json';feedback.write_text(json.dumps(commands),encoding='utf8')
    environment=dict(os.environ);environment['PYTHONPATH']=str(tools)+os.pathsep+environment.get('PYTHONPATH','')
    def run(args):
        result=subprocess.run([sys.executable,str(tools/'faie_memory.py'),*args],capture_output=True,text=True,encoding='utf8',timeout=20,env=environment)
        return result,json.loads(result.stdout) if result.returncode==0 else None
    cases=[]
    original,old=run(['--checkpoint',str(a.checkpoint),'--query','source of water'])
    assert original.returncode==0 and old['found'] and old['value']=='spring';cases.append('Real CLI process retrieves learned cross-language concept')
    update,result=run(['--checkpoint',str(a.checkpoint),'--feedback',str(feedback),'--output-checkpoint',str(new),'--query',query])
    assert update.returncode==0,(update.stderr,update.stdout)
    assert result['found'] and result['value']=='Room5' and result['weights_before_sha256']!=result['weights_after_sha256'] and result['feedback'][1]['updated']
    cases.append('Owner feedback changes encoder parameters and exact facts in a new checkpoint')
    again,restored=run(['--checkpoint',str(new),'--query',query]);assert again.returncode==0 and restored['value']=='Room5' and restored['weights_after_sha256']==result['weights_after_sha256']
    cases.append('Independent process restart preserves learned parameters and exact payload')
    refused,_=run(['--checkpoint',str(a.checkpoint),'--feedback',str(feedback),'--output-checkpoint',str(new)])
    assert refused.returncode!=0;cases.append('CLI refuses existing checkpoint destination')
    bad=folder/'unapproved.json';commands[0]['owner_approved']=False;bad.write_text(json.dumps(commands),encoding='utf8')
    rejected,_=run(['--checkpoint',str(a.checkpoint),'--feedback',str(bad),'--output-checkpoint',str(folder/'rejected')])
    assert rejected.returncode!=0 and not (folder/'rejected').exists();cases.append('Unapproved feedback is not published')
    report={'all_pass':True,'cases':[{'name':name,'pass':True} for name in cases],'cli_sha256':hashlib.sha256((tools/'faie_memory.py').read_bytes()).hexdigest(),'gate_sha256':hashlib.sha256(here.read_bytes()).hexdigest()}
    with a.out.open('x',encoding='utf8') as file:json.dump(report,file,indent=2)
    print(json.dumps({'checks':len(cases),'all_pass':True}))
if __name__=='__main__':main()
