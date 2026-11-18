import copy
import json
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

source=Path(__file__).resolve().parents[1]/'tools/faie_catalog.py'
if not source.exists():source=Path(__file__).with_name('faie_catalog.py')
spec=importlib.util.spec_from_file_location('catalog',source)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class CatalogGate(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        (self.root/'binary').write_bytes(b'native')
        (self.root/'config').write_text(json.dumps({'exe':str(self.root/'binary'),'model_name':'test','args':['--max-context','500']}))
        self.p={'model_id':'test','declared_context_tokens':1000,'configured_context_tokens':500,
                'health_url':'http://127.0.0.1:8315/health','binary':str(self.root/'binary'),
                'config':str(self.root/'config'),'source_directories':[str(self.root/'weights')],
                'provenance':'test fixture','license':'test'}
        self.manifest={'schema_version':1,'profiles':[self.p]}
    def tearDown(self):self.temp.cleanup()
    def test_valid(self):self.assertEqual(len(m.validate_manifest(self.manifest)),1)
    def test_context_cannot_be_inflated(self):
        self.p['configured_context_tokens']=1001
        with self.assertRaises(ValueError):m.validate_manifest(self.manifest)
    def test_no_remote_health(self):
        self.p['health_url']='https://example.org/health'
        with self.assertRaises(ValueError):m.validate_manifest(self.manifest)
    def test_missing_binary(self):
        (self.root/'binary').unlink()
        with self.assertRaises(ValueError):m.validate_manifest(self.manifest)
    def test_duplicate_model(self):
        self.manifest['profiles'].append(copy.deepcopy(self.p))
        with self.assertRaises(ValueError):m.validate_manifest(self.manifest)
    def test_configured_identity_is_checked(self):
        self.p['model_id']='different'
        with self.assertRaises(ValueError):m.validate_manifest(self.manifest)
    def test_embedding_does_not_inherit_chat_profile(self):
        inv={'models':[{'id':'embedding','role':'embedding','dir':str(self.root/'weights'),
                       'arch':'bert','bytes':20,'ctx':100}]}
        result=m.catalog(self.manifest,inv)
        self.assertIsNone(result['models'][0]['profile_model_id'])
        self.assertEqual(result['profiles'][0]['health']['status'],'not_probed')
    def test_live_context_must_be_verified(self):
        for value,expected in [(None,False),('500',False),(True,False),(499,False),(501,False),(500,True)]:
            with self.subTest(value=value):
                opener=MagicMock()
                opener.open.return_value.__enter__.return_value.read.return_value=json.dumps({'status':'ok','model':'test','max_context':value}).encode()
                with patch.object(m.urllib.request,'build_opener',return_value=opener):result=m.health(self.p)
                self.assertIs(result['available'],expected)
                self.assertIs(result['context_matches_profile'],expected)
    def test_opener_failure_fails_closed(self):
        with patch.object(m.urllib.request,'build_opener',side_effect=OSError('injected')):
            self.assertFalse(m.health(self.p)['available'])

if __name__=='__main__':unittest.main()
