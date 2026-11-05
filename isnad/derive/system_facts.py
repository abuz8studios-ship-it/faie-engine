"""Read-only snapshot of the machine facts the spec and report state (nothing is changed).

Every value is kept with the exact command that produced it and its raw output.
Output: isnad/evidence/system_facts.json
"""
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
FAIE2 = os.path.normpath(os.path.join(HERE, "..", ".."))


def ps(cmd):
    return subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True,
                          errors="replace").stdout.strip()


def run(args):
    return subprocess.run(args, capture_output=True, text=True, errors="replace").stdout.strip()


def main(out=os.path.join(FAIE2, "isnad", "evidence", "system_facts.json")):
    raw = {}
    facts = {}

    def take(key, kind, cmd):
        txt = ps(cmd) if kind == "ps" else run(cmd)
        raw[key] = {"command": cmd if isinstance(cmd, str) else " ".join(cmd), "output": txt}
        return txt

    t = take("computer", "ps", "$env:COMPUTERNAME")
    facts["computer_name"] = t
    t = take("cpu", "ps", "Get-CimInstance Win32_Processor | ForEach-Object { $_.Name + '|' + $_.NumberOfCores + '|' + $_.NumberOfLogicalProcessors }")
    name, cores, threads = t.split("|")
    facts.update(cpu=name.strip(), cpu_cores=int(cores), cpu_threads=int(threads))
    t = take("ram", "ps", "(Get-CimInstance Win32_PhysicalMemory | Measure-Object Capacity -Sum).Sum")
    facts["ram_gb"] = round(int(t) / 2**30)
    t = take("board", "ps", "Get-CimInstance Win32_BaseBoard | ForEach-Object { $_.Manufacturer + '|' + $_.Product }")
    facts["board_manufacturer"], facts["board_product"] = [x.strip() for x in t.split("|")]
    t = take("os", "ps", "Get-CimInstance Win32_OperatingSystem | ForEach-Object { $_.Caption + '|' + $_.BuildNumber }")
    facts["os"], b = t.split("|")
    facts["os_build"] = int(b)
    t = take("gpu_wmi", "ps", "Get-CimInstance Win32_VideoController | Where-Object Name -like '*NVIDIA*' | ForEach-Object { $_.DriverVersion }")
    facts["driver_wddm"] = sorted(set(t.split()))
    q = "index,name,driver_version,pci.bus_id,memory.total,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,driver_model.current"
    t = take("gpus", "run", ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"])
    facts["gpus"] = []
    for line in t.splitlines():
        f = [x.strip() for x in line.split(",")]
        facts["gpus"].append({"index": int(f[0]), "name": f[1], "driver": f[2], "bus": f[3], "memory_total": f[4],
                              "pcie_gen_max": int(f[5]), "pcie_width_current": int(f[6]), "pcie_width_max": int(f[7]),
                              "driver_model": f[8]})
    t = take("bar1", "run", ["nvidia-smi", "-q", "-d", "MEMORY"])
    facts["bar1_total_mib"] = [int(x) for x in re.findall(r"BAR1 Memory Usage\s+Total\s+:\s+(\d+) MiB", t)]
    t = take("topo", "run", ["nvidia-smi", "topo", "-m"])
    m = re.search(r"^GPU0\s+X\s+(\S+)", t, re.M)
    facts["topology_gpu0_gpu1"] = m.group(1) if m else None
    t = take("p2p_read", "run", ["nvidia-smi", "topo", "-p2p", "r"])
    m = re.search(r"^\s*GPU0\s+X\s+(\S+)", t, re.M)
    facts["p2p_read_gpu0_gpu1"] = m.group(1) if m else None
    t = take("nvcc", "run", ["nvcc", "--version"])
    m = re.search(r"release (\d+\.\d+)", t)
    facts["cuda"] = m.group(1) if m else None
    t = take("tdr", "ps", "(Get-ItemProperty 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers' -Name TdrDelay -ErrorAction SilentlyContinue).TdrDelay")
    facts["tdr_delay_s"] = int(t) if t.strip() else None
    t = take("power_plan", "run", ["powercfg", "/getactivescheme"])
    m = re.search(r"\((.+)\)", t)
    facts["power_plan"] = m.group(1) if m else t
    t = take("deviceguard", "ps", "$d = Get-CimInstance -Namespace root\\Microsoft\\Windows\\DeviceGuard -ClassName Win32_DeviceGuard; "
                                  "'' + $d.VirtualizationBasedSecurityStatus + '|' + ($d.SecurityServicesRunning -join ',')")
    vbs, svc = t.split("|")
    facts["vbs_running"] = vbs.strip() == "2"
    facts["hvci_running"] = "2" in svc.split(",")
    t = take("counts", "ps", "'' + (Get-Process).Count + '|' + (Get-Service | Where-Object Status -eq Running).Count + '|' + (Get-Service).Count")
    p, r, a = t.split("|")
    facts.update(processes_now=int(p), services_running_now=int(r), services_total_now=int(a))

    res = {"taken_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "facts": facts, "raw": raw}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
