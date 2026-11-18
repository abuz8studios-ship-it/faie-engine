"""Bounded independent FAIE jobs from an owner-authored manifest.

This is parallel task execution, not learned delegation or automatic model loading.
Every job receives a different, nonoverlapping workspace. No automatic merge.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from faie_agent import Agent, AgentError, LocalClient, WorkspaceTools, encoded


def run_swarm(manifest, receipt_root, *, workers=2, client_factory=LocalClient):
    jobs = manifest['jobs']
    if not isinstance(jobs, list) or not 1 <= len(jobs) <= 8 or not 1 <= workers <= 8:
        raise AgentError('Use 1..8 jobs and 1..8 workers')
    root = Path(receipt_root).resolve()
    workspaces = [Path(j['workspace']).resolve(strict=True) for j in jobs]
    for i, a in enumerate(workspaces):
        if root.is_relative_to(a) or a.is_relative_to(root):
            raise AgentError('Receipts and all workspaces must be disjoint')
        for b in workspaces[i+1:]:
            if a.is_relative_to(b) or b.is_relative_to(a):
                raise AgentError('Swarm workspaces must not overlap')
    # Preflight all job configs before dispatch, so an invalid later job cannot
    # cause a partially launched swarm. Jobs cannot provide executable tool code.
    prepared = []
    for job, workspace in zip(jobs, workspaces):
        tools = WorkspaceTools(workspace, writable=job.get('allow_write', False), checks=job.get('checks', {}))
        if set(job.get('required_checks', [])) - set(tools.checks):
            raise AgentError('Required check not configured')
        if not isinstance(job.get('task'), str) or not job['task'] or not job.get('model'):
            raise AgentError('Every job needs a task and explicit model')
        prepared.append((job, tools, client_factory(job.get('base_url', 'http://127.0.0.1:8310/v1'))))
    root.mkdir(parents=True, exist_ok=False)

    def run(item):
        i, (job, tools, client) = item
        try:
            return Agent(client, job['model'], tools, root / f'job-{i:02d}',
                         max_steps=manifest.get('max_steps', 12), max_tokens=manifest.get('max_tokens', 2048),
                         timeout=manifest.get('timeout', 300), thinking=manifest.get('thinking', True),
                         max_request_bytes=manifest.get('max_request_bytes', 100_000),
                         required_checks=job.get('required_checks', [])).run(job['task'])
        except Exception as e:
            return {'status': 'failed', 'error': type(e).__name__ + ': ' + str(e)[:1000], 'model': job['model']}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run, enumerate(prepared)))
    summary = {'status': 'verified' if all(r['status'] == 'verified' for r in results) else 'not_fully_verified',
               'workers': workers, 'jobs': results,
               'note': 'Independent jobs; no automatic merge, weight learning, or cross-model quality claim.'}
    (root / 'swarm.json').write_bytes(encoded(summary))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True, help='Trusted owner-authored JSON')
    p.add_argument('--receipts', type=Path, required=True)
    p.add_argument('--workers', type=int, default=2)
    a = p.parse_args()
    result = run_swarm(json.loads(a.manifest.read_text(encoding='utf-8')), a.receipts, workers=a.workers)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result['status'] == 'verified' else 1


if __name__ == '__main__':
    raise SystemExit(main())
