"""Launch both CPU workers, or read their persisted status on demand. No notifications."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs" / "phase25"
LINES = ("K562", "RPE1")


def now():
    return datetime.now(timezone.utc)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    # A Windows reader or file indexer can briefly hold the previous status
    # file open. Keep the complete temporary file and retry the atomic swap.
    for attempt in range(11):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == 10:
                raise
            time.sleep(min(.025 * (2**attempt), 1.))


def age(job):
    return (now() - datetime.fromisoformat(job["heartbeat"])).total_seconds()


def status(folder):
    info = read(folder / "job.json")
    if not info:
        raise SystemExit("No job file in the requested directory.")
    # A replacement worker can finish an interrupted line while its
    # original sibling continues. Keep both visible in the status view.
    retry = read(folder / "recovery.json")
    if retry and not retry.get("finished") and age(retry) < 60:
        info["retry_attempts"] = retry["attempts"]
        info["recovery_pid"] = retry["pid"]
        info.update(state="running", heartbeat=retry["heartbeat"])
        info["exit_codes"].update(retry["exit_codes"])
        for line, pid in retry["active"].items():
            info["active"][line] = pid
            info["exit_codes"].pop(line, None)
    if info["state"] == "running" and age(info) > 60:
        info["state"] = "stale heartbeat, process state unknown"
    info["heartbeat_age_sec"] = round(age(info))
    info["workers"] = {line: read(folder / line / "status.json") for line in LINES}
    print(json.dumps(info, indent=2))


def memory_available_mb():
    try:
        import psutil
        return int(psutil.virtual_memory().available / 2**20)
    except ImportError:
        return 0


def supervise(folder, sequential=False, worker="run_phase25.py"):
    path = folder / "job.json"
    previous = read(path)
    retry = read(folder / "recovery.json")
    if retry and not retry.get("finished") and age(retry) < 60:
        raise SystemExit("A replacement worker is already running.")
    if previous.get("state") == "running" and age(previous) < 60:
        raise SystemExit("This run already has a live supervisor.")
    pending = list(LINES)
    active = {}
    codes = {}
    log = {"state": "running", "started": now().isoformat(), "pid": os.getpid(),
           "run": folder.name, "exit_codes": codes, "parallel_used": False}
    write(folder.parent / "latest.json", {"run": folder.name})
    last_spawn = 0.
    while pending or active:
        for line in list(active):
            code = active[line].poll()
            if code is not None:
                codes[line] = code
                del active[line]
        available = memory_available_mb()
        # Stagger H5AD loading and avoid starting another interpreter under memory pressure.
        if pending and (not active or (not sequential and available >= 900
                                      and time.monotonic() - last_spawn > 22)):
            line = pending.pop(0)
            cmd = [sys.executable, "-B", "-u", str(ROOT / "scripts" / worker),
                   "--line", line, "--out", str(folder)]
            with (folder / (line + ".log")).open("ab") as fp:
                active[line] = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL,
                                                stdout=fp, stderr=subprocess.STDOUT,
                                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            log["parallel_used"] |= len(active) > 1
            last_spawn = time.monotonic()
        log.update(heartbeat=now().isoformat(), active={k: v.pid for k, v in active.items()},
                   pending=pending, free_mb=available)
        if not active and not pending:
            log["state"] = "failed" if any(codes.values()) else "completed"
        write(path, log)
        if pending or active:
            time.sleep(5)
    return 1 if any(codes.values()) else 0


def main(phase="phase25"):
    base = ROOT / "outputs" / phase
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "resume", "status"])
    parser.add_argument("--run")
    parser.add_argument("--sequential", action="store_true")
    args = parser.parse_args()
    name = args.run
    if not name:
        name = (now().strftime("run_%Y%m%dT%H%M%SZ") if args.action == "start"
                else read(base / "latest.json").get("run"))
    if not name or not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise SystemExit("Specify an existing run ID or start a new run.")
    folder = base / name
    if args.action == "status":
        status(folder)
    else:
        if args.action == "start":
            folder.mkdir(parents=True, exist_ok=False)
        elif not (folder / "job.json").exists():
            raise SystemExit("Missing run to resume.")
        print(f"Run directory {folder}", flush=True)
        sys.exit(supervise(folder, args.sequential, worker=f"run_{phase}.py"))


if __name__ == "__main__":
    main()

