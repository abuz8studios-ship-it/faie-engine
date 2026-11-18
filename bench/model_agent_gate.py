"""Run two fresh independent SAMPLE coding tasks through the live FAIE endpoint."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from faie_swarm import run_swarm


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--thinking', action='store_true')
    p.add_argument('--mixed', action='store_true', help='Use a different data task for the second job')
    a = p.parse_args()
    a.root.mkdir(parents=True, exist_ok=False)
    jobs = []
    for i in range(2):
        workspace = a.root / f'workspace-{i}'
        workspace.mkdir()
        (workspace / 'solution.py').write_text('def sum_positive(values):\n    return sum(values)\n', encoding='utf-8')
        jobs.append({'workspace': str(workspace.resolve()), 'model': a.model, 'allow_write': True,
                     'task': 'Repair solution.py. sum_positive(values) must return the sum of strictly positive integers, '
                             'return 0 for empty input, and not mutate values. Keep only that function, no imports. '
                             'Read the existing file, edit it, then run the correctness check before answering.',
                     'checks': {'correctness': [sys.executable, '-I', str(Path(__file__).with_name('coding_verifier.py').resolve())]},
                     'required_checks': ['correctness']})
        if a.mixed and i == 1:
            (workspace / 'orders.csv').write_text(
                'project,quantity,unit_price,status\n'
                'Juniper,2,14.95,paid\nCedar,3,11.25,paid\nJuniper,9,99.99,cancelled\n'
                'Cedar,1,0.05,paid\nJuniper,4,2.40,paid\nMaple,2,7.99,paid\n'
                'Maple,1,8.00,pending\nCedar,2,3.10,paid\n', encoding='utf-8')
            jobs[-1]['task'] = ('Read orders.csv and create report.json for paid orders only. '
                'The JSON must contain exactly paid_order_count (number), project_totals (project to amount string), '
                'and grand_total (amount string). Line amount is quantity times unit_price; all money strings '
                'must have exactly two decimals. Do not edit orders.csv. Run the correctness check before answering.')
            jobs[-1]['checks'] = {'correctness': [sys.executable, '-I', str(Path(__file__).with_name('data_verifier.py').resolve())]}
    manifest = {'jobs': jobs, 'thinking': a.thinking, 'max_tokens': 3072, 'max_steps': 12, 'timeout': 600}
    (a.root / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    summary = run_swarm(manifest, a.root / 'receipts', workers=a.workers)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if summary['status'] == 'verified' else 1


if __name__ == '__main__':
    raise SystemExit(main())
