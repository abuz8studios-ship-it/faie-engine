import http.client
import json
import subprocess
import threading
import time
from pathlib import Path


def api(port, route, body=None, token=None, timeout=20):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    headers = {"Content-Type":"application/json"}
    if token:
        headers["X-FAIE-Control-Token"] = token
    try:
        c.request("GET" if body is None else "POST",route,None if body is None else json.dumps(body),headers)
        r = c.getresponse()
        raw = r.read()
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status} {route}")
        return json.loads(raw)
    finally:
        c.close()


def main():
    state = api(8340,"/api/studio/gpu-control")
    owned = [w for w in state["workers"] if w["state"]=="running" and w["profile_id"]=="faie-model-selector"]
    assert len(owned)==1
    prior = api(8350,"/health")
    assert prior["active_model"]=="deepseek-v4.1-flash"
    if prior["busy"] or api(8315,"/status")["busy"]:
        raise RuntimeError("Active job; defer activation")
    ps = "$p=Get-NetTCPConnection -LocalPort 8310 -State Listen; Get-CimInstance Win32_Process -Filter ('ProcessId='+$p.OwningProcess) | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"
    front = json.loads(subprocess.check_output(["powershell","-NoProfile","-Command",ps],text=True))
    assert "e:/abu/faie2/serve/fn_server.py" in front["CommandLine"].lower().replace("\\","/") and "fn_backends.brains.json" in front["CommandLine"]
    def boundary():
        try:
            api(8350,"/v1/chat/completions",dict(model="qwen3.8-27b-faie2",messages=[dict(role="user",content="Say 1")],max_tokens=4),timeout=1800)
        except (OSError,RuntimeError):
            pass
    thread = threading.Thread(target=boundary,daemon=True)
    thread.start()
    while thread.is_alive():
        s=api(8350,"/health")
        if s["active_model"]=="qwen3.8-27b-faie2" and s["state"]=="loading":
            break
        time.sleep(.05)
    else:
        raise RuntimeError("Missed owned boundary")
    api(8340,"/api/studio/gpu-control/stop",dict(worker_id=owned[0]["id"]),state["csrf_token"])
    for attempt in range(30):
        try:
            api(8340,"/api/studio/gpu-control/start",dict(profile_id="faie-model-selector"),state["csrf_token"])
            break
        except RuntimeError as exc:
            if "409" not in str(exc) or attempt==29:
                raise
            time.sleep(2)
    for _ in range(600):
        try:
            s=api(8350,"/health")
            if s["state"]=="ready" and len(s["models"])==9:
                break
        except OSError:
            pass
        time.sleep(1)
    else:
        raise RuntimeError("Selector readiness deadline")
    current = json.loads(subprocess.check_output(["powershell","-NoProfile","-Command",ps],text=True))
    assert current==front
    active=subprocess.check_output(["powershell","-NoProfile","-Command","@(Get-NetTCPConnection -LocalPort 8310 -State Established -ErrorAction SilentlyContinue).Count"],text=True)
    if int(active) or api(8350,"/health")["busy"]:
        raise RuntimeError("Defer front restart while requests active")
    subprocess.run(["powershell","-NoProfile","-Command",f"Stop-Process -Id {int(front['ProcessId'])} -ErrorAction Stop"],check=True)
    subprocess.Popen(front["CommandLine"],cwd="E:/ABU/FAIE2/serve",creationflags=subprocess.CREATE_NO_WINDOW,
                     stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    for _ in range(60):
        try:
            rows=api(8310,"/v1/models")["data"]
            if any(r["id"]=="qwen3.5-4b-q4_k_m" and r.get("availability")=="on-demand" for r in rows):
                print("Nine selector routes visible through FAIE",flush=True)
                return
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError("Front readiness deadline")


if __name__=="__main__":
    main()
