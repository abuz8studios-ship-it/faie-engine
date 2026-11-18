"""Own a fixed, owner-configured set of local FAIE workers in one controller job.

No model substitution or unloading between requests. Startup is sequential and
bounded; the process fails if any configured model fails. Existing listeners are
never adopted. Parent controller Windows Job contains this entire process tree.
"""
import argparse,http.client,json,os,socket,subprocess,threading,time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from faie_gpu_control import _WindowsJob,nvidia_telemetry

def trim_loader_pages(process):
    """Release pageable staging mappings after CUDA copies; pinned memory stays pinned."""
    if os.name!='nt':return False
    import ctypes
    from ctypes import wintypes
    psapi=ctypes.WinDLL('psapi',use_last_error=True)
    psapi.EmptyWorkingSet.argtypes=[wintypes.HANDLE]
    psapi.EmptyWorkingSet.restype=wintypes.BOOL
    if not psapi.EmptyWorkingSet(wintypes.HANDLE(int(process._handle))):
        raise ctypes.WinError(ctypes.get_last_error())
    return True

def health(port):
    c=http.client.HTTPConnection('127.0.0.1',port,timeout=2)
    try:
        c.request('GET','/health');r=c.getresponse();raw=r.read(65537)
        if r.status!=200 or len(raw)>65536:return False
        return json.loads(raw).get('status')=='ok'
    except (OSError,ValueError):return False
    finally:c.close()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);args=ap.parse_args()
    cfg=json.loads(args.config.read_text(encoding='utf8'))
    children=[];ready=threading.Event();stop=threading.Event();status={'status':'starting','workers':[]}
    logs=Path(cfg['log_dir']);logs.mkdir(exist_ok=True)
    def snapshot():
        (logs/'pool_status.json').write_text(json.dumps(status,indent=2),encoding='utf8')
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            if self.path!='/health':self.send_error(404);return
            payload=dict(status)
            if ready.is_set() and any(p.poll() is not None for p,j,l in children):payload['status']='failed'
            raw=json.dumps(payload).encode();self.send_response(200 if payload['status']=='ok' else 503)
            self.send_header('Content-Length',str(len(raw)));self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(raw)
        def do_POST(self):
            if self.path not in ('/v1/chat/completions','/v1/completions') or not ready.is_set():self.send_error(503);return
            try:
                n=int(self.headers.get('Content-Length','0'))
                if n<1 or n>1048576 or self.headers.get('Transfer-Encoding'):self.send_error(400);return
                data=self.rfile.read(n);payload=json.loads(data)
                route=next((w for w in cfg['workers'] if w['model']==payload.get('model')),None)
                if route is None:self.send_error(404);return
                c=http.client.HTTPConnection('127.0.0.1',route['port'],timeout=300)
                try:
                    c.request('POST',self.path,data,{'Content-Type':'application/json'})
                    r=c.getresponse();self.send_response(r.status);self.send_header('Content-Type',r.getheader('Content-Type','application/json'));self.send_header('Connection','close');self.end_headers();self.close_connection=True
                    while True:
                        chunk=r.read1(65536)
                        if not chunk:break
                        self.wfile.write(chunk);self.wfile.flush()
                finally:c.close()
            except (OSError,ValueError):self.close_connection=True
    ThreadingHTTPServer.request_queue_size=128
    server=ThreadingHTTPServer(('127.0.0.1',cfg['health_port']),Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    try:
        for w in cfg['workers']:
            with socket.socket() as s:
                if os.name=='nt':s.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
                s.bind(('127.0.0.1',w['port']))
        for w in cfg['workers']:
            free={str(g['index']):g['total_mib']-g['used_mib'] for g in nvidia_telemetry()['gpus']}
            if any(free.get(g,0)<n for g,n in w['min_free_mib'].items()):
                raise RuntimeError(w['id']+' minimum free VRAM preflight failed: '+str(free))
            env=dict(os.environ);env.update(w['env']);env['PYTHONUNBUFFERED']='1';env['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
            log=(logs/(w['id']+'_worker.log')).open('ab',buffering=0)
            p=subprocess.Popen(w['argv'],cwd=w['cwd'],env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            try:job=_WindowsJob(p)
            except Exception:p.terminate();log.close();raise
            children.append((p,job,log));status['workers'].append(dict(id=w['id'],pid=p.pid,port=w['port'],state='starting'));snapshot()
            deadline=time.monotonic()+420
            while not health(w['port']):
                if p.poll() is not None:raise RuntimeError(w['id']+' exited during startup')
                if time.monotonic()>deadline:raise RuntimeError(w['id']+' readiness deadline')
                time.sleep(1)
            if w['id'] in ('qwen','flashnext'):
                status['workers'][-1]['loader_pages_reclaimed']=trim_loader_pages(p)
            status['workers'][-1]['state']='ready';status['gpu_snapshot']=nvidia_telemetry()['gpus'];snapshot()
        status['status']='ok';ready.set();snapshot()
        while True:
            if any(p.poll() is not None for p,j,l in children):raise RuntimeError('A configured model worker exited')
            time.sleep(1)
    except Exception as e:
        status.update(status='failed',error=str(e));snapshot();raise
    finally:
        for p,j,l in reversed(children):
            j.close()
            if p.poll() is None:p.terminate()
            l.close()
        server.shutdown();server.server_close()

if __name__=='__main__':main()
