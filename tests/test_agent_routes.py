import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

source = Path(__file__).resolve().parents[1] / 'learning' / 'point_agents.py'
if not source.exists(): source = Path(__file__).with_name('point_agents_scoped.py')
spec = importlib.util.spec_from_file_location('point_agents', source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class RouteGate(unittest.TestCase):
    def setUp(self):
        self.h = {'model': {'default': 'cloud-brain', 'provider': 'cloud'},
            'providers': {'faie-local': {'api': 'http://127.0.0.1:8310/v1'},
                          'other': {'context_length': 999}},
            'fallback_providers': [{'provider': 'cloud'}], 'unrelated': 'retained'}
        self.c = {'models': {'providers': {'faie-local': {'baseUrl': 'http://127.0.0.1:8310/v1',
                    'models': [{'id': 'old', 'name': 'stale', 'maxTokens': 48000}]}, 'other': {'x': 2}}},
                  'agents': {'defaults': {'model': {'primary': 'old'}, 'other': True}}}

    def test_explicit_make_default_is_local(self):
        h,c = module.transform(self.h,self.c,'glm-5.3-flash',262144,True)
        self.assertEqual(h['model']['provider'],'faie-local')
        self.assertEqual(h['model']['api_mode'],'chat_completions')
        self.assertEqual(h['fallback_providers'],[])
        self.assertEqual(c['models']['providers']['faie-local']['models'][0]['maxTokens'],8192)

    def test_unrelated_default_is_preserved_without_flag(self):
        h,_ = module.transform(self.h,self.c,'glm-5.3-flash',262144)
        self.assertEqual(h['model'],self.h['model'])
        self.assertEqual(h['fallback_providers'],self.h['fallback_providers'])

    def test_unrelated_sections_and_inputs_preserved(self):
        h0,c0=copy.deepcopy(self.h),copy.deepcopy(self.c)
        h,c=module.transform(self.h,self.c,'deepseek-v4.1-flash',65536,True)
        self.assertEqual(self.h,h0);self.assertEqual(self.c,c0)
        self.assertEqual(h['providers']['other'],self.h['providers']['other'])
        self.assertEqual(c['models']['providers']['other'],self.c['models']['providers']['other'])
        self.assertEqual(c['agents']['defaults']['other'],True)

    def test_context_gate(self):
        with self.assertRaises(ValueError):module.transform(self.h,self.c,'deepseek-v4.1-flash',1048576)

    def test_remote_provider_is_rejected(self):
        self.h['providers']['faie-local']['api']='https://example.com/v1'
        with self.assertRaises(ValueError):module.transform(self.h,self.c,'glm-5.3-flash',262144)

    def test_transaction_rolls_back_first_write(self):
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/'a',Path(d)/'b';a.write_bytes(b'old-a');b.write_bytes(b'old-b')
            original=module.atomic_bytes
            def fail_second(path,data):
                if path==b:raise OSError('injected failure')
                original(path,data)
            with patch.object(module,'atomic_bytes',side_effect=fail_second):
                with self.assertRaises(OSError):module.apply_changes([(a,b'old-a',b'new-a'),(b,b'old-b',b'new-b')])
            self.assertEqual(a.read_bytes(),b'old-a');self.assertEqual(b.read_bytes(),b'old-b')
            self.assertEqual(len(list(Path(d).glob('*.before_faie_*'))),2)

    def test_concurrent_change_refuses_before_writes(self):
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'a';a.write_bytes(b'other')
            with self.assertRaises(RuntimeError):module.apply_changes([(a,b'old',b'new')])
            self.assertEqual(a.read_bytes(),b'other')


if __name__=='__main__':unittest.main()
