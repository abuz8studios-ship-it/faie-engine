"""Opt-in FAIE agent entry point with owner-loaded learned semantic recall."""
import argparse,json
from pathlib import Path
from faie_agent import Agent,LocalClient
from faie_semantic_tools import SemanticWorkspaceTools,SemanticMemory

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True);p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--memory-checkpoint',type=Path,required=True);p.add_argument('--task',required=True)
    p.add_argument('--receipts',type=Path,required=True);p.add_argument('--base-url',default='http://127.0.0.1:8310/v1')
    p.add_argument('--max-steps',type=int,default=8);p.add_argument('--max-tokens',type=int,default=1024)
    p.add_argument('--timeout',type=float,default=120);p.add_argument('--max-request-bytes',type=int,default=100000)
    p.add_argument('--no-thinking',action='store_true');p.add_argument('--allow-write',action='store_true')
    p.add_argument('--checks',type=Path);p.add_argument('--require-check',action='append',default=[]);a=p.parse_args()
    checks=json.loads(a.checks.read_text(encoding='utf8')) if a.checks else {}
    memory=SemanticMemory.load(a.memory_checkpoint)
    tools=SemanticWorkspaceTools(a.workspace,memory=memory,writable=a.allow_write,checks=checks)
    agent=Agent(LocalClient(a.base_url),a.model,tools,a.receipts,max_steps=a.max_steps,max_tokens=a.max_tokens,timeout=a.timeout,
                max_request_bytes=a.max_request_bytes,thinking=not a.no_thinking,required_checks=a.require_check)
    result=agent.run(a.task);print(json.dumps(result,ensure_ascii=True))
    return 0 if result['status'] in ('verified','completed_unverified') else 1
if __name__=='__main__':raise SystemExit(main())
