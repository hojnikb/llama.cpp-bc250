#!/usr/bin/env python3
# flashnext test helper: takes memory step by step until MemAvailable is down to --target-free MiB (or --max MiB are
# taken), holds it for --hold seconds, then gives it all back. It never pushes MemAvailable below --target-free - 2 steps:
# if something else takes memory meanwhile, it gives steps back.
import argparse, sys, time

def avail_mib():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    return -1

ap = argparse.ArgumentParser()
ap.add_argument("--target-free", type=int, default=1000)
ap.add_argument("--step", type=int, default=64)
ap.add_argument("--interval", type=float, default=0.5)
ap.add_argument("--delay", type=float, default=5)
ap.add_argument("--hold", type=float, default=30)
ap.add_argument("--max", type=int, default=8192)
a = ap.parse_args()

time.sleep(a.delay)
blocks = []
t_full = None
t0 = time.time()
low = avail_mib()
while True:
    av = avail_mib()
    low = min(low, av)
    taken = len(blocks) * a.step
    if av < a.target_free - 2 * a.step and blocks:
        blocks.pop()  # something else needs it: give a step back
    elif t_full is None and av - a.step >= a.target_free and taken + a.step <= a.max:
        b = bytearray(a.step << 20)
        b[::4096] = b"\x01" * ((a.step << 20) // 4096)  # touch every page
        blocks.append(b)
    elif t_full is None:
        t_full = time.time()
        print(f"memhog: holding {taken} MiB after {t_full - t0:.1f} s, MemAvailable {av} MiB", flush=True)
    if t_full is not None and time.time() - t_full >= a.hold:
        break
    time.sleep(a.interval)
print(f"memhog: released {len(blocks) * a.step} MiB, lowest MemAvailable {low} MiB", flush=True)
