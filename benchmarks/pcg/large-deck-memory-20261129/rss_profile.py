#!/usr/bin/env python3
"""Run a command, sample its RSS every 50 ms, and print each log line with time and RSS."""
import subprocess, sys, threading, time
t0 = time.time()
p = subprocess.Popen(sys.argv[1:], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
rss = [0]; peak = [0]; samples = []
def sample():
    while p.poll() is None:
        try:
            for line in open(f"/proc/{p.pid}/status"):
                if line.startswith("VmRSS"):
                    rss[0] = int(line.split()[1]); peak[0] = max(peak[0], rss[0])
                    samples.append((time.time() - t0, rss[0]))
        except OSError:
            pass
        time.sleep(0.05)
threading.Thread(target=sample, daemon=True).start()
last = 0
for line in p.stdout:
    now = time.time() - t0
    seg = [r for t, r in samples if t >= last]
    print(f"{now:8.2f}s rss={rss[0]/1048576:6.2f}G segpeak={max(seg, default=0)/1048576:6.2f}G | {line.rstrip()[:150]}")
    last = now
p.wait()
print(f"exit {p.returncode}, peak {peak[0]/1048576:.2f} GiB")
