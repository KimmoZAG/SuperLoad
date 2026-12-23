"""Refuse to start if another workload or an active NPU is visible."""
import os
import re
import subprocess
import sys
from pathlib import Path
from time import sleep


def snapshot(directory):
    status = subprocess.check_output(["npu-smi", "info"], text=True)
    processes = subprocess.check_output(["ps", "-eo", "pid=,ppid=,comm=,args="], text=True)
    (directory / "devices-before.txt").write_text(status)
    (directory / "processes-before.txt").write_text(processes)
    utilization = re.findall(r"\|\s*\d+\s*\|\s*[0-9a-fA-F:.]+\s*\|\s*(\d+)\s+", status)
    if "No running processes found" not in status or utilization != ["0"]:
        sys.exit("Paused: NPU occupied or its utilization could not be verified.\n" + status)
    rows = {int(pid): (int(ppid), comm, args)
            for pid, ppid, comm, args in (line.split(None, 3) for line in processes.splitlines())}
    ancestors = set()
    pid = os.getpid()
    while pid in rows and pid not in ancestors:
        ancestors.add(pid)
        pid = rows[pid][0]
    others = [(pid, comm, args[:180]) for pid, (parent, comm, args) in rows.items()
              if pid not in ancestors and comm not in {"coder", "ps"}]
    return others


def require_idle(directory):
    probes = {"npu-smi info"}
    for program in ('/910B2/{getline; print $10" / "$12" MB"; exit}', '/910B2/{getline; print $6"%"; exit}'):
        probes.update((f"awk {program}", f"/bin/bash -c npu-smi info 2>/dev/null | awk '{program}' || echo n/a"))
    for _ in range(12):
        others = snapshot(directory)
        if not others:
            print("NPU idle; no other server jobs found.", flush=True)
            return
        if any(args not in probes for _, _, args in others):
            sys.exit("Paused: another server process is present: " + repr(others))
        sleep(0.27)
    sys.exit("Paused: Coder's device-status probes overlapped every process snapshot.")


def main():
    require_idle(Path.cwd())
    os.execv(sys.executable, [sys.executable, "-u", "run.py", *sys.argv[1:]])

if __name__ == "__main__":
    main()
