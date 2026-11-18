"""Start the FAIE front door (:8310) or exclusive selector (:8350) detached, same argv the live processes used.
Run via WMI (Win32_Process.Create) so the child is not tied to the calling shell. usage: launch_detached.py selector|frontdoor"""
import os, subprocess, sys, time
PY = r"C:\Program Files\Python311\python.exe"
LOGS = r"C:\Users\wirec\Documents\Codex\2026-11-17\files-pasted-by-the-user-faie\outputs\exclusive_models"
which = sys.argv[1]
env = dict(os.environ)
if which == "selector":
    argv = [PY, r"E:\ABU\FAIE2\serve\faie_model_selector.py", "--config", r"E:\ABU\FAIE2\registry\exclusive_models\selector.json"]
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="GPU-fb33697c-5dda-d5b2-8e4d-81c9931a4b23,GPU-4fe3e37b-ed5d-e408-ccdf-df9057d77ae0")
    env.pop("FAIE2_HOST_KV", None)
    log = os.path.join(LOGS, "selector_stdout_restart_20261117.log")
elif which == "frontdoor":
    argv = [PY, "E:/ABU/FAIE2/serve/fn_server.py", "--port", "8310", "--ctx", "16384", "--snapshots", "4", "--config", "E:/ABU/FAIE2/serve/fn_backends.brains.json"]
    log = os.path.join(LOGS, "frontdoor_stdout_restart_20261117.log")
else:
    raise SystemExit("selector|frontdoor")
cwd = r"E:\ABU\FAIE2\serve"
flags = 0x00000008 | 0x00000200 | 0x08000000  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
f = open(log, "ab", buffering=0); f.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} start {which}\n".encode())
p = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, creationflags=flags, close_fds=True)
open(os.path.join(LOGS, f"{which}_restart_pid.txt"), "w").write(str(p.pid))
