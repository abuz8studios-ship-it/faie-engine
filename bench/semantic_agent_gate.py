"""FAIE agent-tool integration without a network, using a scripted client."""
import argparse,hashlib,json,sys,tempfile
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--scratch-directory',type=Path,required=True);a=p.parse_args()
    here=Path(__file__).resolve();modules=here.parent
    if not (modules/'faie_semantic_tools.py').exists():modules=modules.parent/'tools'
    sys.path.insert(0,r'E:\ABU\FAIE2\tools');sys.path.insert(0,str(modules))
    from faie_semantic_tools import SemanticWorkspaceTools,SemanticMemory
    from faie_agent import Agent
    memory=SemanticMemory.load(a.checkpoint);folder=Path(tempfile.mkdtemp(prefix='semantic_agent_',dir=a.scratch_directory.resolve()))
    workspace=folder/'workspace';workspace.mkdir();tools=SemanticWorkspaceTools(workspace,memory=memory)
    report={'module_sha256':hashlib.sha256((modules/'faie_semantic_tools.py').read_bytes()).hexdigest(),
      'gate_sha256':hashlib.sha256(here.read_bytes()).hexdigest(),'cases':[],'all_pass':False}
    def record(name):report['cases'].append({'name':name,'pass':True})
    with a.out.open('x',encoding='utf8') as output:
        try:
            before=hashlib.sha256(memory._weights.tobytes()).hexdigest();steps=memory.steps
            result=tools.execute('recall_memory',json.dumps({'query':'source of water'}),10)
            assert result['ok'] and result['found'] and result['fact']['value']=='spring';record('Learned recall available as a FAIE tool')
            key=result['fact']['key'];typed=memory.recall_exact(__import__('faie_memory_arena').MemoryKey(**key))
            head=__import__('faie_memory_arena').MemoryKey(**key)
            tail=next(memory._record(i)[0] for i in range(memory.capacity) if memory._record(i) and memory._record(i)[0]!=head)
            memory.link(head,'controlled_test_link',tail)
            links=tools.execute('related_memory',json.dumps({**key,'relation':'controlled_test_link'}),10)
            assert links['ok'] and len(links['relations'])==1 and links['relations'][0]['relation']=='controlled_test_link'
            record('FAIE tool exposes explicit typed relationships')
            memory.remember(__import__('faie_memory_arena').MemoryKey(**key),b'updated-source')
            result=tools.execute('recall_memory',json.dumps({'query':'source of water'}),10)
            assert result['found'] and result['fact']['value']=='updated-source' and result['fact']['revision']==typed.revision+1
            record('Agent tool observes corrected payload, not an old semantic cache')
            assert tools.execute('related_memory',json.dumps({**key,'relation':'controlled_test_link'}),10)['relations']==[]
            record('Agent relation tool rejects links to superseded fact generations')
            for arguments in ['{"query":"x","query":"y"}','{"query":1}','{"query":"x","path":"outside"}','[]']:
                assert not tools.execute('recall_memory',arguments,10)['ok']
            record('Duplicate, malformed and additional memory arguments rejected')
            assert not tools.execute('learn_memory','{}',10)['ok'];assert not tools.execute('remember_memory','{}',10)['ok']
            record('Model tools cannot create facts or fabricate supervised feedback')
            assert not tools.execute('recall_memory',json.dumps({'query':'علم'}),10)['found'];record('Ambiguous root abstains through agent interface')
            assert not tools.execute('write_file',json.dumps({'path':'x','content':'x','expected_sha256':''}),10)['ok'];record('Memory integration does not grant workspace write permission')
            class Client:
                def __init__(self):self.calls=0
                def complete(self,request,timeout):
                    self.calls+=1
                    if self.calls==1:
                        assert any(t['function']['name']=='recall_memory' for t in request['tools'])
                        message={'role':'assistant','content':None,'tool_calls':[{'id':'memory1','type':'function','function':{'name':'recall_memory','arguments':json.dumps({'query':'source of water'})}}]};reason='tool_calls'
                    else:
                        data=json.loads(request['messages'][-1]['content']);assert data['fact']['value']=='updated-source'
                        message={'role':'assistant','content':'updated-source'};reason='stop'
                    return {'model':request['model'],'choices':[{'message':message,'finish_reason':reason}],'usage':{}}
            client=Client();agent=Agent(client,'scripted-control',tools,folder/'receipts',max_steps=3,max_tokens=128,timeout=20)
            result=agent.run('Retrieve the current source value.')
            assert result['status']=='completed_unverified' and result['answer']=='updated-source' and client.calls==2
            record('Existing FAIE Agent executes memory tool then consumes its current result')
            assert hashlib.sha256(memory._weights.tobytes()).hexdigest()==before and memory.steps==steps
            record('Read-only agent session does not train encoder or invent labels')
            report['all_pass']=True
        except Exception as error:report['error']=type(error).__name__+': '+str(error);raise
        finally:json.dump(report,output,indent=2);output.flush()
    print(json.dumps({'checks':len(report['cases']),'all_pass':report['all_pass']}))
if __name__=='__main__':main()
