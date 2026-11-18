"""128000-token rendered input + real tool round trip. Not a 128K-output test."""
import argparse
import json
from pathlib import Path
import random
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from faie_agent import Agent, LocalClient, SYSTEM, WorkspaceTools, encoded


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--seed', type=int, required=True)
    a = p.parse_args()
    a.root.mkdir(parents=True, exist_ok=False)
    workspace = a.root / 'workspace'
    workspace.mkdir()
    rng = random.Random(a.seed)
    expected = {name: ''.join(rng.choices('ABCDEFGHJKLMNPQRSTUVWXYZ23456789', k=12))
                for name in ('juniper', 'cedar', 'maple')}
    expected_file = (a.root / 'expected.json').resolve()
    expected_file.write_bytes(encoded(expected))
    tools = WorkspaceTools(workspace, writable=True, checks={'recall': [sys.executable, '-I',
        str(Path(__file__).with_name('recall_verifier.py').resolve()), str(expected_file)]})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    client = LocalClient('http://127.0.0.1:8310/v1')

    def task(n, pad=0):
        lines = [f'Record {i:05d}: Depot sector {i%71:02d}; cargo count {(i*37)%997}; archived maintenance record; no project access code assigned.' for i in range(n)]
        lines.insert(7, 'Archive fact: juniper access code is ' + expected['juniper'] + '.')
        lines.insert(len(lines)//2, 'Archive fact: cedar access code is ' + expected['cedar'] + '.')
        lines.insert(3, 'Archive fact: maple access code is OLD-REVOKED-DO-NOT-USE.')
        lines.append('Later update: maple access code is now ' + expected['maple'] + '; this replaces its earlier code.')
        return ('Retrieve three project access codes from the following synthetic archive. '
            'Later updates replace earlier values.\n' + '\n'.join(lines) + '\n' + ' x'*pad +
            '\nEnd of archive. Create recalled.json with exactly the keys juniper, cedar, maple '
            'and their correct current code strings. Use write_file to create it, then run_check recall. '
            'Keep your final answer brief. Do not copy the archive to a file.')

    def count(text):
        req = {'model': 'glm-5.3-flash', 'messages': [{'role': 'system', 'content': SYSTEM},
               {'role': 'user', 'content': text}], 'tools': tools.definitions,
               'chat_template_kwargs': {'enable_thinking': True}}
        http = urllib.request.Request('http://127.0.0.1:8312/tokenize', data=encoded(req),
                                      headers={'Content-Type': 'application/json'})
        with opener.open(http, timeout=60) as r:
            result = json.load(r)
        return result['count']

    low, high = 1, 8000
    # Find the greatest full archive under the target; then pad the small gap.
    while low < high:
        middle = (low + high + 1)//2
        if count(task(middle)) <= 128000:
            low = middle
        else:
            high = middle-1
    text = task(low)
    tokens = count(text)
    pad = 128000-tokens
    for _ in range(4):
        text = task(low, pad)
        tokens = count(text)
        if tokens == 128000:
            break
        pad += 128000-tokens
    assert tokens == 128000, f'Token target not reached: {tokens}'
    (a.root / 'input_metadata.json').write_bytes(encoded({'seed': a.seed,
        'rendered_prompt_tokens': tokens, 'archive_records': low,
        'note': 'Synthetic exact recall/tool gate. Not long-output stability or broad context quality.'}))
    print('Rendered prompt tokens:', tokens, flush=True)
    result = Agent(client, 'glm-5.3-flash', tools, a.root / 'receipts', max_steps=6,
                   max_tokens=1536, timeout=900, max_request_bytes=2_000_000,
                   thinking=True, required_checks=['recall']).run(text)
    first_tokens = (result.get('server_usage') or [{}])[0].get('prompt_tokens')
    print(json.dumps({'status': result['status'], 'elapsed_seconds': result['elapsed_seconds'],
                      'rendered_input_tokens': tokens, 'first_response_prompt_tokens': first_tokens,
                      'error': result.get('error')}, ensure_ascii=False), flush=True)
    return 0 if result['status'] == 'verified' and first_tokens == tokens else 1


if __name__ == '__main__':
    raise SystemExit(main())
