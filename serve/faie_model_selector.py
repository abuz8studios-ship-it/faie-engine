"""Fixed-profile exclusive FAIE serving: select one model, own only its child tree."""
import argparse,http.client,json,os,socket,subprocess,threading,time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from faie_gpu_control import _WindowsJob
from faie_model_pool import trim_loader_pages

class Selector:
    def __init__(self,cfg):
        self.cfg=cfg;self.profiles={p['model']:p for p in cfg['workers']}
        self.snapshot_lock=threading.Lock();self.lock=threading.Lock();self.slots=threading.BoundedSemaphore(5)
        self.active=None;self.child=None;self.job=None;self.log=None;self.state='idle';self.error=None
        self.logs=Path(cfg['log_dir']);self.logs.mkdir(exist_ok=True)
    def snapshot(self):
        result=dict(status='ok',mode='exclusive-on-demand',state=self.state,
                    busy=self.lock.locked(),active_model=self.active,model_pid=self.child.pid if self.child else None,
                    models=[dict(id=p['model'],context_capacity=p['context'],loaded=p['model']==self.active and self.state=='ready',availability='on-demand') for p in self.profiles.values()],error=self.error)
        with self.snapshot_lock:
            target=self.logs/'selector_state.json';temp=self.logs/'selector_state.tmp'
            temp.write_text(json.dumps(result,indent=2),encoding='utf8');temp.replace(target)
        return result
    def stop(self):
        if self.job:self.job.close()
        if self.child:
            try:self.child.wait(timeout=15)
            except subprocess.TimeoutExpired:self.child.kill();self.child.wait(timeout=10)
        if self.log:self.log.close()
        self.child=self.job=self.log=None;self.active=None
    def start(self,model):
        if model not in self.profiles:raise ValueError('Unknown model; select one of the four registered model IDs')
        if self.active==model and self.child and self.child.poll() is None and self.state=='ready':return
        previous=self.active
        self.state='switching';self.error=None;self.snapshot();self.stop()
        try:self._load(model)
        except Exception as error:
            self.stop();self.error=str(error);self.state='failed';self.snapshot()
            if previous and previous!=model:
                try:self._load(previous)
                except Exception:self.stop();self.state='failed';self.snapshot()
            raise
    def _load(self,model):
        p=self.profiles[model];self.active=model;self.state='loading';self.snapshot()
        with socket.socket() as probe:
            if os.name=='nt':probe.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
            probe.bind(('127.0.0.1',p['port']))
        env=dict(os.environ)
        for name in ('FN_ONE_CARD','FAIE2_HOST_KV'):env.pop(name,None)
        env.update(p.get('env',{}));env['PYTHONUNBUFFERED']='1';env['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
        self.log=(self.logs/(p['id']+'_worker.log')).open('ab',buffering=0)
        self.child=subprocess.Popen(p['argv'],cwd=p['cwd'],env=env,stdout=self.log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        self.job=_WindowsJob(self.child)
        deadline=time.monotonic()+p.get('startup_timeout',600)
        while True:
            if self.child.poll() is not None:raise RuntimeError(model+' exited during loading; see owned worker log')
            c=http.client.HTTPConnection('127.0.0.1',p['port'],timeout=2)
            try:
                c.request('GET','/health');r=c.getresponse();body=json.loads(r.read(65536))
                if r.status==200 and body.get('status')=='ok':break
            except (OSError,ValueError):pass
            finally:c.close()
            if time.monotonic()>deadline:raise RuntimeError(model+' startup deadline')
            time.sleep(1)
        if p['id'] in ('qwen','flashnext'):trim_loader_pages(self.child)
        self.state='ready';self.snapshot()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);args=ap.parse_args()
    cfg=json.loads(args.config.read_text(encoding='utf8'));owner=Selector(cfg)
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def setup(self):super().setup();self.connection.settimeout(30)
        def log_message(self,*args):pass
        def respond(self,code,obj):
            raw=json.dumps(obj).encode();self.send_response(code);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        def do_GET(self):
            if self.path=='/health':return self.respond(200,owner.snapshot())
            if self.path in ('/v1/models','/models'):
                return self.respond(200,dict(object='list',data=[dict(id=p['model'],object='model',owned_by='faie',loaded=p['model']==owner.active and owner.state=='ready',context_length=p['context'],availability='on-demand') for p in owner.profiles.values()]))
            self.respond(404,dict(error='Unknown endpoint'))
        def do_POST(self):
            if self.path not in ('/v1/chat/completions','/v1/completions'):return self.respond(404,dict(error='Unknown endpoint'))
            acquired=False;locked=False;started=False;c=None
            try:
                lengths=self.headers.get_all('Content-Length',[])
                if len(lengths)!=1 or self.headers.get('Transfer-Encoding'):return self.respond(400,dict(error='Exactly one Content-Length and no Transfer-Encoding required'))
                n=int(lengths[0])
                if n<1 or n>64*1024*1024:return self.respond(413,dict(error='Request exceeds 64MiB'))
                data=self.rfile.read(n)
                if len(data)!=n:return self.respond(400,dict(error='Incomplete body'))
                payload=json.loads(data);model=payload.get('model') if isinstance(payload,dict) else None
                if model not in owner.profiles:return self.respond(404,dict(error='Unknown registered model'))
                acquired=owner.slots.acquire(blocking=False)
                if not acquired:return self.respond(503,dict(error='Exclusive model queue full'))
                locked=owner.lock.acquire(timeout=900)
                if not locked:return self.respond(503,dict(error='Exclusive model queue deadline'))
                owner.start(model)
                c=http.client.HTTPConnection('127.0.0.1',owner.profiles[model]['port'],timeout=1800)
                c.request('POST',self.path,data,{'Content-Type':'application/json'})
                r=c.getresponse();self.send_response(r.status);self.send_header('Content-Type',r.getheader('Content-Type','application/json'));self.send_header('Connection','close');self.end_headers();started=True;self.close_connection=True
                while True:
                    chunk=r.read1(65536)
                    if not chunk:break
                    self.wfile.write(chunk);self.wfile.flush()
            except (OSError,ValueError,RuntimeError,TimeoutError) as e:
                if not started:
                    try:self.respond(503,dict(error=str(e)))
                    except OSError:pass
                self.close_connection=True
            finally:
                if c:c.close()
                if locked:owner.lock.release()
                if acquired:owner.slots.release()
    ThreadingHTTPServer.request_queue_size=128
    server=ThreadingHTTPServer(('127.0.0.1',cfg.get('port',8350)),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        with owner.lock:owner.start(cfg['default_model'])
        while thread.is_alive():time.sleep(1)
    finally:owner.stop();server.shutdown();server.server_close()

if __name__=='__main__':main()
