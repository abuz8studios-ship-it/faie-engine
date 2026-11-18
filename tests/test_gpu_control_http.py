"""HTTP boundary tests against actual loopback servers, with no inference."""
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest

HERE = Path(__file__).resolve().parent
BACKEND = Path(os.environ.get('FAIE_CONTROL_TEST_MODULE', str(HERE.parent / 'backend' / 'faie_gpu_control.py'))).parent
sys.path.insert(0, str(BACKEND))
from faie_control_server import make_server
from faie_gpu_control import ControlError


class DummyController:
    def __init__(self): self.actions = []; self.routes=[]
    def state(self): return dict(gpus=[], profiles=[], workers=[], topology={}, limitations=[])
    def start(self, profile_id):
        self.actions.append(('start',profile_id))
        return dict(id='owned',profile_id=profile_id,state='running')
    def stop(self, worker_id):
        self.actions.append(('stop',worker_id))
        return dict(id=worker_id,state='stopped')
    def model_routes(self): return [dict(route) for route in self.routes]
    def resolve_model(self, route_id):
        route=next((dict(r) for r in self.routes if r['id']==route_id),None)
        if route is None: raise ControlError('No owned route',409)
        return route


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.dist = self.root / 'dist'
        self.dist.mkdir()
        (self.dist / 'index.html').write_text('<h1>FAIE test</h1>')
        (self.root / 'private.txt').write_text('PRIVATE_SENTINEL_742')
        self.received = []
        received = self.received
        class Upstream(BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def do_GET(self):
                received.append((self.path,b'',dict(self.headers)))
                self.send_response(200)
                self.send_header('Content-Type','application/json')
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}' if self.path=='/health' else b'{"data":[{"id":"upstream-model"}]}' if self.path=='/v1/models' else b'{"bench":true}')
            def do_POST(self):
                data = self.rfile.read(int(self.headers.get('Content-Length','0')))
                received.append((self.path, data, dict(self.headers)))
                self.send_response(200)
                self.send_header('Content-Type','text/event-stream')
                self.end_headers()
                self.wfile.write(b'data: {"choices":[]}\n\ndata: [DONE]\n\n')
        self.upstream = ThreadingHTTPServer(('127.0.0.1',0), Upstream)
        self.ut = threading.Thread(target=self.upstream.serve_forever, daemon=True)
        self.ut.start()
        self.controller = DummyController()
        class Memory:
            def status(self): return dict(available=True,mode='read-only')
            def query(self,body):
                if not isinstance(body,dict) or set(body)!={'query'}: raise ValueError('Only query accepted')
                return dict(ok=True,found=True,value='spring')
        self.server = make_server(self.controller, port=0, dist=self.dist, upstream=f'http://127.0.0.1:{self.upstream.server_address[1]}',memory=Memory())
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]
        status,body = self.request('GET','/api/studio/gpu-control')
        self.assertEqual(200,status)
        self.token = json.loads(body)['csrf_token']

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)
        self.upstream.shutdown()
        self.upstream.server_close()
        self.ut.join(2)
        self.tmp.cleanup()

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection('127.0.0.1',self.port,timeout=3)
        try:
            conn.request(method,path,body=body,headers=headers or {})
            response = conn.getresponse()
            return response.status,response.read()
        finally: conn.close()

    def headers(self):
        return {'Content-Type':'application/json','X-FAIE-Control-Token':self.token}

    def test_same_origin_control_action(self):
        h = self.headers()
        h['Origin'] = f'http://127.0.0.1:{self.port}'
        status,_ = self.request('POST','/api/studio/gpu-control/start',b'{"profile_id":"a"}',h)
        self.assertEqual(200,status)
        self.assertEqual([('start','a')],self.controller.actions)

    def test_missing_token_cannot_mutate(self):
        status,_ = self.request('POST','/api/studio/gpu-control/start',b'{"profile_id":"a"}',{'Content-Type':'application/json'})
        self.assertEqual(403,status)
        self.assertEqual([],self.controller.actions)

    def test_cross_origin_even_with_token_refused(self):
        for origin in ['http://evil.example','null',f'http://127.0.0.1:{self.port}.evil.example']:
            h=self.headers(); h['Origin']=origin
            status,_=self.request('POST','/api/studio/gpu-control/start',b'{"profile_id":"a"}',h)
            self.assertEqual(403,status)
        self.assertEqual([],self.controller.actions)

    def test_dns_rebinding_host_refused(self):
        status,_=self.request('GET','/api/studio/gpu-control',headers={'Host':f'evil.example:{self.port}'})
        self.assertEqual(403,status)

    def test_absolute_form_proxy_refused(self):
        status,_=self.request('GET','http://evil.example/v1/models')
        self.assertIn(status,(400,403))
        self.assertEqual([],self.received)

    def test_command_and_pid_injection_refused(self):
        for payload in [dict(profile_id='a',argv=['bad']),dict(worker_id='x',pid=1)]:
            endpoint='start' if 'profile_id' in payload else 'stop'
            status,_=self.request('POST','/api/studio/gpu-control/'+endpoint,json.dumps(payload),self.headers())
            self.assertEqual(400,status)
        self.assertEqual([],self.controller.actions)

    def test_malformed_json_duplicate_fields_and_nan_refused(self):
        for body in [b'broken',b'{"profile_id":"a","profile_id":"b"}',b'{"profile_id":NaN}',b'\xff']:
            status,_=self.request('POST','/api/studio/gpu-control/start',body,self.headers())
            self.assertEqual(400,status)
        self.assertEqual([],self.controller.actions)

    def test_inference_body_can_exceed_control_limit(self):
        payload = {'model': 'upstream-model', 'messages': [{'role': 'user', 'content': 'x' * 1100000}]}
        status, _ = self.request('POST', '/v1/chat/completions', json.dumps(payload), self.headers())
        self.assertEqual(200, status)
        self.assertEqual(payload, json.loads(self.received[-1][1]))

    def test_inference_body_byte_limit_is_bounded(self):
        h = self.headers(); h['Content-Length'] = str(64 * 1024 * 1024 + 1)
        status, _ = self.request('POST', '/v1/chat/completions', b'{}', h)
        self.assertEqual(413, status)

    def test_oversized_body_refused(self):
        h=self.headers();h['Content-Length']='1048577'
        status,_=self.request('POST','/api/studio/gpu-control/start',b'{}',h)
        self.assertEqual(413,status)

    def test_static_traversal_refused(self):
        for path in ['/../private.txt','/%2e%2e/private.txt','/%5c..%5cprivate.txt']:
            status,body=self.request('GET',path)
            self.assertIn(status,(400,403))
            self.assertNotIn(b'PRIVATE_SENTINEL_742',body)

    def test_legacy_global_restart_refused(self):
        status,_=self.request('POST','/api/studio/restart',b'{}',self.headers())
        self.assertEqual(403,status)
        self.assertEqual([],self.received)

    def test_actual_stream_proxy_preserves_sse(self):
        status,body=self.request('POST','/v1/chat/completions',b'{"stream":true}',self.headers())
        self.assertEqual(200,status)
        self.assertIn(b'data: [DONE]',body)
        self.assertEqual('/v1/chat/completions',self.received[0][0])
        self.assertNotIn('X-FAIE-Control-Token',self.received[0][2])

    def test_remote_upstream_rejected(self):
        for upstream in ['http://evil.example:1234','https://127.0.0.1:1234','http://127.0.0.1:1234/hidden','http://user@127.0.0.1:1234']:
            with self.assertRaises(ValueError): make_server(self.controller,port=0,dist=self.dist,upstream=upstream)

    def test_memory_query_token_and_field_boundary(self):
        path='/api/studio/semantic-memory/query'
        status,_=self.request('POST',path,b'{"query":"source of water"}',{'Content-Type':'application/json'})
        self.assertEqual(403,status)
        status,body=self.request('POST',path,b'{"query":"source of water"}',self.headers())
        self.assertEqual(200,status)
        self.assertEqual('spring',json.loads(body)['value'])
        status,_=self.request('POST',path,b'{"query":"x","checkpoint":"bad"}',self.headers())
        self.assertEqual(400,status)

    def test_bench_get_is_proxied_not_spa(self):
        status,body=self.request('GET','/bench/gates')
        self.assertEqual(200,status)
        self.assertEqual({'bench':True},json.loads(body))
        self.assertEqual('/bench/gates',self.received[0][0])

    def route(self):
        return dict(id='faie:owned',object='model',owned_by='faie',name='Owned',gpu_uuids=['GPU-QA'],endpoint_port=self.upstream.server_address[1],model_id='actual-native-alias',worker_id='worker',readiness='unverified')

    def test_owned_model_route_rewrites_only_registered_destination(self):
        self.controller.routes=[self.route()]
        status,_=self.request('POST','/v1/chat/completions',json.dumps(dict(model='faie:owned',messages=[])),self.headers())
        self.assertEqual(200,status)
        self.assertEqual('actual-native-alias',json.loads(self.received[0][1])['model'])

    def test_unknown_or_stopped_owned_route_has_no_fallback(self):
        self.controller.routes=[]
        status,_=self.request('POST','/v1/chat/completions',json.dumps(dict(model='faie:owned',messages=[])),self.headers())
        self.assertEqual(409,status)
        self.assertEqual([],self.received)

    def test_model_list_merges_ready_owned_route_without_destination(self):
        self.controller.routes=[self.route()]
        status,body=self.request('GET','/v1/models')
        self.assertEqual(200,status)
        models={m['id']:m for m in json.loads(body)['data']}
        self.assertIn('upstream-model',models)
        self.assertEqual('ready',models['faie:owned']['readiness'])
        self.assertNotIn('endpoint_port',models['faie:owned'])
        self.assertNotIn('model_id',models['faie:owned'])

    def test_recursive_owned_route_refused(self):
        route=self.route();route['endpoint_port']=self.port
        self.controller.routes=[route]
        status,_=self.request('POST','/v1/chat/completions',json.dumps(dict(model='faie:owned',messages=[])),self.headers())
        self.assertEqual(409,status)


if __name__=='__main__': unittest.main(verbosity=2)
