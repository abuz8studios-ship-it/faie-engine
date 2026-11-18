"""CPU protocol and failure-path gates. Scripted models are explicitly not quality evidence."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from faie_agent import Agent, AgentError, LocalClient, WorkspaceTools
from faie_swarm import run_swarm


def answer(text='done', **extra):
    return {'model': 'sample', 'choices': [{'finish_reason': 'stop',
            'message': {'role': 'assistant', 'content': text}}], **extra}


def calls(name, args, call_id='call-1'):
    r = answer()
    r['choices'][0] = {'finish_reason': 'tool_calls', 'message': {'role': 'assistant', 'content': None,
        'tool_calls': [{'id': call_id, 'type': 'function',
                        'function': {'name': name, 'arguments': json.dumps(args)}}]}}
    return r


class Scripted:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def complete(self, request, timeout):
        # Snapshot because the real request is serialized before later appends.
        self.requests.append(json.loads(json.dumps(request)))
        return next(self.responses)


class AgentGate(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.workspace = self.root / 'workspace'
        self.workspace.mkdir()
        self.tools = WorkspaceTools(self.workspace, writable=True)

    def tearDown(self):
        self.temp.cleanup()

    def agent(self, responses, **kwargs):
        self.client = Scripted(responses)
        return Agent(self.client, 'sample', self.tools, self.root / 'receipt', **kwargs)

    def test_actual_tool_result_roundtrip(self):
        (self.workspace / 'a.txt').write_text('unique-data', encoding='utf-8')
        result = self.agent([calls('read_file', {'path': 'a.txt'}), answer()]).run('read')
        self.assertEqual(result['status'], 'completed_unverified')
        self.assertIn('unique-data', self.client.requests[1]['messages'][-1]['content'])
        self.assertTrue((self.root / 'receipt/checkpoint.json').exists())

    def test_stale_hash_prevents_overwrite(self):
        p = self.workspace / 'a.txt'
        p.write_text('before')
        r = self.tools.execute('write_file', json.dumps({'path': 'a.txt', 'content': 'after', 'expected_sha256': 'bad'}))
        self.assertFalse(r['ok'])
        self.assertEqual(p.read_text(), 'before')

    def test_write_requires_opt_in(self):
        tools = WorkspaceTools(self.workspace)
        self.assertFalse(tools.execute('write_file', '{}')['ok'])

    def test_traversal_and_metadata_denied(self):
        for name in ('../secret', '.git/config', '.faie-agent/state', 'C:secret', 'a.txt:stream'):
            with self.subTest(name=name):
                self.assertFalse(self.tools.execute('read_file', json.dumps({'path': name}))['ok'])

    def test_link_escape_denied(self):
        outside = self.root / 'outside'
        outside.mkdir()
        link = self.workspace / 'link'
        try:
            link.symlink_to(outside, target_is_directory=True)
        except OSError:
            self.skipTest('Symlink permission unavailable')
        with self.assertRaises(AgentError):
            self.tools.path('link/secret')

    def test_schema_error_returns_to_model(self):
        result = self.agent([calls('read_file', {'path': 'a', 'line_count': True}), answer()]).run('read')
        self.assertEqual(result['status'], 'completed_unverified')
        self.assertFalse(json.loads(self.client.requests[1]['messages'][-1]['content'])['ok'])

    def test_unknown_tool_returns_error(self):
        result = self.agent([calls('shell', {'cmd': 'bad'}), answer()]).run('read')
        self.assertEqual(result['status'], 'completed_unverified')
        self.assertIn('Unknown', self.client.requests[1]['messages'][-1]['content'])

    def test_duplicate_ids_rejected_before_side_effect(self):
        r = calls('write_file', {'path': 'a', 'content': 'x', 'expected_sha256': ''})
        r['choices'][0]['message']['tool_calls'] *= 2
        self.assertEqual(self.agent([r]).run('write')['status'], 'failed')
        self.assertFalse((self.workspace / 'a').exists())

    def test_length_never_executes_partial_tool(self):
        r = calls('write_file', {'path': 'a', 'content': 'x', 'expected_sha256': ''})
        r['choices'][0]['finish_reason'] = 'length'
        self.assertEqual(self.agent([r]).run('write')['status'], 'output_budget_exhausted')
        self.assertFalse((self.workspace / 'a').exists())

    def test_context_limit_does_not_drop_history(self):
        a = self.agent([], max_request_bytes=10)
        self.assertEqual(a.run('read')['status'], 'context_budget_exhausted')
        self.assertEqual(len(a.messages), 2)
        self.assertFalse(self.client.requests)

    def test_step_budget(self):
        result = self.agent([calls('list_files', {'path': '.'})], max_steps=1).run('read')
        self.assertEqual(result['status'], 'budget_exhausted')

    def test_wrong_model_rejected(self):
        self.assertEqual(self.agent([answer(model='wrong')]).run('read')['status'], 'failed')

    def test_required_check_runs_after_final(self):
        self.tools = WorkspaceTools(self.workspace, checks={'gate': [sys.executable, '-I', '-c', 'print("PASS")']})
        result = self.agent([answer()], required_checks=['gate']).run('read')
        self.assertEqual(result['status'], 'verified')
        self.assertEqual(result['checks']['gate'], 0)

    def test_failed_verification_cannot_claim_verified(self):
        self.tools = WorkspaceTools(self.workspace, checks={'gate': [sys.executable, '-I', '-c', 'raise SystemExit(3)']})
        result = self.agent([answer('all tests passed')], required_checks=['gate'], max_steps=1).run('read')
        self.assertEqual(result['status'], 'verification_failed')

    def test_verifier_failure_is_returned_for_repair(self):
        self.tools = WorkspaceTools(self.workspace, checks={'gate': [sys.executable, '-I', '-c', 'raise SystemExit(3)']})
        result = self.agent([answer('done'), answer('still done')], required_checks=['gate'], max_steps=2).run('read')
        self.assertEqual(result['status'], 'verification_failed')
        self.assertIn('Runtime verification failed', self.client.requests[1]['messages'][-1]['content'])

    def test_noisy_process_is_stopped_and_failed(self):
        self.tools = WorkspaceTools(self.workspace, checks={'gate': [sys.executable, '-I', '-c', 'print("x"*50000)']})
        result = self.tools.execute('run_check', '{"name":"gate"}')
        self.assertFalse(result['ok'])
        self.assertTrue(result['truncated'])

    def test_changed_verifier_is_rejected(self):
        verifier = self.root / 'verifier.py'
        verifier.write_text('print("old")')
        tools = WorkspaceTools(self.workspace, checks={'gate': [sys.executable, '-I', str(verifier)]})
        verifier.write_text('print("new")')
        self.assertFalse(tools.execute('run_check', '{"name":"gate"}')['ok'])

    def test_check_invalidation_after_write(self):
        self.tools = WorkspaceTools(self.workspace, writable=True,
                                    checks={'gate': [sys.executable, '-I', '-c', 'pass']})
        self.tools.execute('run_check', '{"name":"gate"}')
        self.assertTrue(self.tools.passed)
        self.assertTrue(self.tools.execute('write_file', '{"path":"a","content":"x","expected_sha256":""}')['ok'])
        self.assertFalse(self.tools.passed)

    def test_timeout(self):
        self.tools = WorkspaceTools(self.workspace, checks={'gate': [sys.executable, '-I', '-c', 'import time; time.sleep(2)']})
        self.assertFalse(self.tools.execute('run_check', '{"name":"gate"}', timeout=0.02)['ok'])

    def test_receipts_outside_workspace(self):
        with self.assertRaises(AgentError):
            Agent(Scripted([]), 'sample', self.tools, self.workspace / 'receipt')

    def test_receipts_never_overwritten(self):
        a = self.agent([answer()])
        a.run('a')
        with self.assertRaises(FileExistsError):
            self.agent([answer()])

    def test_remote_endpoint_denied(self):
        for url in ('https://example.org/v1', 'http://localhost/v1', 'http://127.0.0.1/v1?q=x', 'http://u:p@127.0.0.1/v1'):
            with self.assertRaises(AgentError):
                LocalClient(url)

    def test_swarm_rejects_overlap_before_dispatch(self):
        jobs = [{'model': 'sample', 'task': 'a', 'workspace': str(self.workspace)}] * 2
        with self.assertRaises(AgentError):
            run_swarm({'jobs': jobs}, self.root / 'swarm')
        self.assertFalse((self.root / 'swarm').exists())

    def test_swarm_collects_separate_receipts(self):
        second = self.root / 'second'
        second.mkdir()
        jobs = [{'model': 'sample', 'task': 'a', 'workspace': str(w)} for w in (self.workspace, second)]
        r = run_swarm({'jobs': jobs}, self.root / 'swarm', client_factory=lambda _: Scripted([answer()]))
        self.assertEqual(r['status'], 'not_fully_verified')
        self.assertEqual(len(r['jobs']), 2)
        self.assertTrue((self.root / 'swarm/job-01/result.json').exists())


if __name__ == '__main__':
    unittest.main()
