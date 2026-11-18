"""FAIE GPU worker ownership and conservative admission control (stdlib only).

Reservations are scheduling estimates, NOT hardware-enforced CUDA memory limits.
Only children started by this instance can be stopped. Existing GPU jobs are
observed for capacity and are never adopted, changed, or terminated.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import threading
import time
import uuid


class ControlError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def nvidia_telemetry():
    fields = "index,uuid,name,memory.total,memory.used,utilization.gpu"
    result = subprocess.run(["nvidia-smi", "--query-gpu=" + fields,
                             "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, timeout=8,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise ControlError("GPU telemetry unavailable; admission is disabled", 503)
    gpus = []
    try:
        for row in csv.reader(io.StringIO(result.stdout)):
            if not row:
                continue
            index, device_uuid, name, total, used, util = [s.strip() for s in row]
            gpus.append(dict(index=int(index), uuid=device_uuid, name=name,
                             total_mib=int(total), used_mib=int(used),
                             utilization_pct=float(util)))
    except (ValueError, TypeError):
        raise ControlError("GPU telemetry is incomplete; admission is disabled", 503)
    topology = dict(summary="Not measured", p2p_read="unknown", p2p_write="unknown")
    try:
        for mode, key in [("r", "p2p_read"), ("w", "p2p_write")]:
            p = subprocess.run(["nvidia-smi", "topo", "-p2p", mode],
                               capture_output=True, text=True, timeout=5,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            table = p.stdout.split("Legend:")[0]
            if p.returncode == 0:
                topology[key] = "unsupported" if re.search(r"\b(?:GNS|CNS|TNS|NS)\b", table) else (
                    "reported supported" if re.search(r"\bOK\b", table) else "unknown")
        topology["summary"] = "Driver topology report; CUDA transfer bandwidth is not benchmarked"
    except (OSError, subprocess.TimeoutExpired):
        pass
    return dict(gpus=gpus, topology=topology)


class _WindowsJob:
    """Own only our newly started child and descendants; close kills the job."""
    def __init__(self, process):
        self.handle = None
        if os.name != "nt":
            return
        import ctypes
        from ctypes import wintypes
        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                        ("PerJobUserTimeLimit", ctypes.c_int64), ("LimitFlags", wintypes.DWORD),
                        ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t),
                        ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]
        class IO(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in
                        ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                         "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]
        class EXTENDED(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k.CreateJobObjectW.restype = wintypes.HANDLE
        k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        k.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        handle = k.CreateJobObjectW(None, None)
        info = EXTENDED()
        info.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE
        if not handle:
            raise OSError("Cannot create worker ownership job")
        if not k.SetInformationJobObject(handle, 9, ctypes.byref(info), ctypes.sizeof(info)) or not k.AssignProcessToJobObject(handle, wintypes.HANDLE(int(process._handle))):
            k.CloseHandle(handle)
            raise OSError("Cannot contain worker process; start refused")
        self.handle, self.kernel = handle, k

    def close(self):
        if self.handle:
            self.kernel.TerminateJobObject(self.handle, 1)
            self.kernel.CloseHandle(self.handle)
            self.handle = None


class GPUController:
    def __init__(self, profiles_path, data_dir, telemetry=None, popen_factory=None):
        self.profiles_path = Path(profiles_path)
        self.data_dir = Path(data_dir).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.telemetry = telemetry or nvidia_telemetry
        self.popen_factory = popen_factory or subprocess.Popen
        self._real_popen = popen_factory is None
        self.lock = threading.RLock()
        self.workers = {}
        self._cached_telemetry = None
        self._telemetry_at = 0

    @staticmethod
    def _drain_log(pipe, log):
        """Bound each worker log to one MiB; retain the latest output segment."""
        try:
            while True:
                chunk = pipe.read1(65536)
                if not chunk:
                    break
                if log.tell() + len(chunk) > 1024 * 1024:
                    log.seek(0)
                    log.truncate(0)
                log.write(chunk)
        except (OSError, ValueError):
            pass
        finally:
            pipe.close()

    @staticmethod
    def _close_log(w):
        pump = w.get("_pump")
        if pump is not None:
            pump.join(timeout=2)
        w["_log"].close()

    def _profiles(self):
        if not self.profiles_path.exists():
            return []
        if self.profiles_path.stat().st_size > 256 * 1024:
            raise ControlError("Profile registry exceeds 256 KiB", 503)
        try:
            raw = json.loads(self.profiles_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            raise ControlError("Profile registry is unreadable or invalid JSON", 503)
        if not isinstance(raw, dict) or raw.get("version") != 1 or not isinstance(raw.get("profiles"), list) or len(raw["profiles"]) > 64:
            raise ControlError("Unsupported profile registry", 503)
        seen = set()
        for p in raw["profiles"]:
            if not isinstance(p, dict) or not isinstance(p.get("id"), str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", p["id"]) or p["id"] in seen:
                raise ControlError("Invalid or duplicate profile ID", 503)
            seen.add(p["id"])
        return raw["profiles"]

    def _observe(self, fresh=False):
        if not fresh and self._cached_telemetry and time.monotonic() - self._telemetry_at < 2:
            return self._cached_telemetry
        try:
            obs = self.telemetry()
        except ControlError:
            raise
        except Exception:
            raise ControlError("GPU telemetry unavailable; admission is disabled", 503)
        if not isinstance(obs, dict) or not isinstance(obs.get("gpus"), list) or not obs["gpus"]:
            raise ControlError("No GPU telemetry; admission is disabled", 503)
        ids = set()
        for g in obs["gpus"]:
            if not isinstance(g, dict) or not isinstance(g.get("uuid"), str) or not g["uuid"].startswith("GPU-") or g["uuid"] in ids:
                raise ControlError("Invalid GPU identity telemetry", 503)
            ids.add(g["uuid"])
            for name in ("total_mib", "used_mib", "utilization_pct"):
                n = g.get(name)
                if isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n) or n < 0:
                    raise ControlError("Invalid GPU capacity telemetry", 503)
            if g["total_mib"] <= 0 or g["used_mib"] > g["total_mib"] or g["utilization_pct"] > 100:
                raise ControlError("Inconsistent GPU telemetry", 503)
        self._cached_telemetry, self._telemetry_at = obs, time.monotonic()
        return obs

    def _refresh(self):
        for w in self.workers.values():
            if w["state"] == "running":
                code = w["_process"].poll()
                if code is not None:
                    w["state"] = "exited" if code == 0 else "failed"
                    w["exit_code"] = code
                    w["_job"].close()
                    self._close_log(w)

    def _validate(self, p, obs):
        if p.get("enabled") is not True:
            raise ControlError(p.get("disabled_reason") or "Profile is not enabled by the owner", 409)
        argv = p.get("argv")
        if not isinstance(argv, list) or not 1 <= len(argv) <= 128 or any(not isinstance(a, str) or not a or "\x00" in a or len(a) > 8192 for a in argv):
            raise ControlError("Profile must contain a fixed executable argument array", 409)
        executable = Path(argv[0])
        shells = {"cmd", "cmd.exe", "powershell", "powershell.exe", "pwsh", "pwsh.exe", "bash", "sh", "wscript.exe", "cscript.exe"}
        if not executable.is_absolute() or not executable.is_file() or executable.name.lower() in shells or executable.suffix.lower() in {".bat", ".cmd", ".ps1", ".sh"}:
            raise ControlError("Use an absolute worker executable, not a shell or shared launcher", 409)
        if not isinstance(p.get("cwd"), str):
            raise ControlError("Profile working directory is invalid", 409)
        cwd = Path(p["cwd"])
        if not cwd.is_absolute() or not cwd.is_dir():
            raise ControlError("Profile working directory is invalid", 409)
        devices = p.get("gpu_uuids")
        known = {g["uuid"]: g for g in obs["gpus"]}
        if not isinstance(devices, list) or not devices or any(not isinstance(d, str) or d not in known for d in devices) or len(devices) != len(set(devices)):
            raise ControlError("Profile must select distinct GPUs by current UUID", 409)
        reserve = p.get("reserve_mib")
        if isinstance(reserve, bool) or not isinstance(reserve, int) or reserve < 1 or reserve > 1024 * 1024:
            raise ControlError("Profile requires a positive per-GPU reservation in MiB", 409)
        env = p.get("env", {})
        if not isinstance(env, dict) or len(env) > 32 or any(not isinstance(k, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) or not isinstance(v, str) or len(v) > 8192 or "\x00" in v or k.upper() in {"CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "PATH", "PYTHONPATH", "COMSPEC", "SYSTEMROOT"} for k, v in env.items()):
            raise ControlError("Invalid profile environment overrides", 409)
        if "endpoint_port" in p or "model_id" in p:
            port, model_id = p.get("endpoint_port"), p.get("model_id")
            if isinstance(port, bool) or not isinstance(port, int) or not 1024 <= port <= 65535:
                raise ControlError("Profile endpoint_port must be a loopback TCP port", 409)
            if not isinstance(model_id, str) or not 1 <= len(model_id) <= 128 or model_id.startswith("faie:") or any(ord(c) < 32 for c in model_id):
                raise ControlError("Profile model_id is invalid", 409)
        for d in devices:
            reserved = sum(w["reserve_mib"] for w in self.workers.values() if w["state"] == "running" and d in w["gpu_uuids"])
            if known[d]["used_mib"] + reserved + reserve + 512 > known[d]["total_mib"]:
                raise ControlError("Insufficient available VRAM on " + d + "; live use, managed reservations and 512 MiB headroom are counted", 409)
        return argv, cwd, devices, reserve, env

    @staticmethod
    def _public(w):
        return {k: v for k, v in w.items() if not k.startswith("_")}

    def state(self):
        with self.lock:
            self._refresh()
            error = None
            try:
                obs = self._observe()
            except ControlError as e:
                obs, error = dict(gpus=[], topology={"summary": "Unavailable", "p2p_read": "unknown", "p2p_write": "unknown"}), str(e)
            profiles = []
            try:
                for p in self._profiles():
                    reason = error
                    if not reason:
                        try:
                            self._validate(p, obs)
                        except ControlError as e:
                            reason = str(e)
                    profiles.append(dict(id=p["id"], label=str(p.get("label", p["id"]))[:128],
                                         gpu_uuids=p.get("gpu_uuids", []), reserve_mib=p.get("reserve_mib", 0),
                                         available=not reason, reason=reason))
            except ControlError as e:
                error = str(e)
            return dict(gpus=obs["gpus"], topology=obs.get("topology", {}), profiles=profiles,
                        workers=[self._public(w) for w in self.workers.values()], telemetry_error=error,
                        limitations=["VRAM reservations are conservative admission estimates, not hard device quotas.",
                                     "Live VRAM use plus all active reservations is counted; this can double-count managed allocations.",
                                     "Only workers launched by this controller instance can be stopped.",
                                     "GPU affinity requires worker support for CUDA_VISIBLE_DEVICES; this is not a security boundary.",
                                     "External workloads can allocate after admission; capacity cannot be guaranteed.",
                                     "Cross-GPU transfers and model splitting require separate runtime support and benchmarks."])

    def start(self, profile_id):
        if not isinstance(profile_id, str):
            raise ControlError("profile_id must be a string")
        with self.lock:
            self._refresh()
            if len(self.workers) >= 256:
                raise ControlError("Session worker history is full; restart the controller after stopping owned workers", 409)
            profiles = self._profiles()
            p = next((p for p in profiles if p["id"] == profile_id), None)
            if p is None:
                raise ControlError("Unknown owner-configured profile", 404)
            if any(w["profile_id"] == profile_id and w["state"] == "running" for w in self.workers.values()):
                raise ControlError("This profile already has a running worker", 409)
            argv, cwd, devices, reserve, extra_env = self._validate(p, self._observe(fresh=True))
            if p.get("endpoint_port"):
                if any(w["state"] == "running" and w.get("endpoint_port") == p["endpoint_port"] for w in self.workers.values()):
                    raise ControlError("Profile endpoint is reserved by another owned worker", 409)
                try:
                    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                        if os.name == "nt":
                            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                        probe.bind(("127.0.0.1", p["endpoint_port"]))
                except OSError:
                    raise ControlError("Profile endpoint is already in use or unavailable; existing listeners are not adopted", 409)
            worker_id = uuid.uuid4().hex
            env = os.environ.copy()
            env.update(extra_env)
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
            log = (self.data_dir / (worker_id + ".log")).open("w+b", buffering=0)
            proc = None
            try:
                proc = self.popen_factory(argv, cwd=str(cwd), env=env, shell=False,
                                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE if self._real_popen else log, stderr=subprocess.STDOUT,
                                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                job = _WindowsJob(proc) if self._real_popen else _WindowsJob.__new__(_WindowsJob)
                if not self._real_popen:
                    job.handle = None
            except Exception:
                if proc is not None and proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                if proc is not None and getattr(proc, "stdout", None) is not None:
                    proc.stdout.close()
                log.close()
                raise ControlError("Worker start failed; see owner profile and executable availability", 503)
            w = dict(id=worker_id, profile_id=profile_id, pid=proc.pid,
                     gpu_uuids=list(devices), reserve_mib=reserve, state="running",
                     started_at=time.time(), error=None, _process=proc, _job=job, _log=log)
            if p.get("endpoint_port"):
                w.update(endpoint_port=p["endpoint_port"], model_id=p["model_id"], label=str(p.get("label", profile_id))[:128])
            if self._real_popen:
                w["_pump"] = threading.Thread(target=self._drain_log, args=(proc.stdout, log), daemon=True)
                w["_pump"].start()
            self.workers[worker_id] = w
            self._write_state()
            return self._public(w)

    def model_routes(self):
        """Return immutable launch-time endpoints for live owned workers only."""
        with self.lock:
            self._refresh()
            return [dict(id="faie:" + w["profile_id"], object="model", owned_by="faie", name=w.get("label", w["profile_id"]),
                         gpu_uuids=w["gpu_uuids"], endpoint_port=w["endpoint_port"], model_id=w["model_id"],
                         worker_id=w["id"], readiness="unverified")
                    for w in self.workers.values() if w["state"] == "running" and "endpoint_port" in w]

    def resolve_model(self, route_id):
        route = next((m for m in self.model_routes() if m["id"] == route_id), None)
        if route is None:
            raise ControlError("Selected FAIE model has no running owned worker", 409)
        return route

    def stop(self, worker_id):
        if not isinstance(worker_id, str):
            raise ControlError("worker_id must be a string")
        with self.lock:
            self._refresh()
            w = self.workers.get(worker_id)
            if w is None:
                raise ControlError("Worker is not owned by this controller instance", 404)
            if w["state"] == "running":
                proc = w["_process"]
                # Keep the original process handle; do not look up a recyclable PID.
                w["_job"].close()
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)
                w["state"], w["exit_code"] = "stopped", proc.returncode
                self._close_log(w)
            self._write_state()
            return self._public(w)

    def _write_state(self):
        target = self.data_dir / "last_session.json"
        temp = self.data_dir / "last_session.tmp"
        temp.write_text(json.dumps(dict(version=1, workers=[self._public(w) for w in self.workers.values()]), indent=2), encoding="utf-8")
        temp.replace(target)

    def close(self):
        with self.lock:
            for worker_id in list(self.workers):
                self.stop(worker_id)
