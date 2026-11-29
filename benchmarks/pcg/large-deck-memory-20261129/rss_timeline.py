#!/usr/bin/env python3
"""Run a command; print RSS (GiB) once a second and at each log line."""
import subprocess, sys, threading, time
t0 = time.time()
p = subprocess.Popen(sys.argv[1:], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
def rss():
    try:
        for line in open(f"/proc/{p.pid}/status"):
            if line.startswith("VmRSS"): return int(line.split()[1]) / 1048576
    except OSError: pass
    return 0.0
def sample():
    while p.poll() is None:
        print(f"{time.time()-t0:7.1f}s {rss():6.2f}", flush=True); time.sleep(1.0)
threading.Thread(target=sample, daemon=True).start()
for line in p.stdout:
    if any(k in line for k in ("assemble K", "build_csr", "levels:", "cycle prepared", "linear solve", "quality checks", "inner iterations", "Solution complete", "PCG:", "Elements:")):
        print(f"{time.time()-t0:7.1f}s {rss():6.2f} | {line.rstrip()[:70]}", flush=True)
p.wait()
