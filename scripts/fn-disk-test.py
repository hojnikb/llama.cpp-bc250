#!/usr/bin/env python3
"""fn-disk-test.py - how fast can the expert reads go from one drive, from another, and from both at once?

    python3 fn-disk-test.py --a /models/Qwen3.8-Flash-Next/ --b /mnt/usb/Qwen3.8-Flash-Next/

Reads random 256 KiB blocks (the expert cache's read size) with O_DIRECT, so the page cache plays no part, from the
GGUF files under each path, with 1, 2, 4 and 8 reads in flight. Then it reads from both drives at the same time. If the
two drives together are clearly faster than A alone, a copy of the model on B (--moe-mirror) can speed up decoding; if
the sum is about the same as A, they share a bottleneck and the copy will not help.

Only reads. Pass a folder (all *.gguf files in it) or files. --seconds sets the time per measurement (default 6).
"""
import argparse
import mmap
import os
import random
import statistics
import sys
import threading
import time

BLOCK = 256 * 1024


def gguf_files(paths):
    files = []
    for path in paths:
        if os.path.isdir(path):
            files += sorted(os.path.join(path, f) for f in os.listdir(path) if f.endswith(".gguf"))
        else:
            files.append(path)
    files = [f for f in files if os.path.isfile(f) and os.path.getsize(f) >= 64 * BLOCK]
    if not files:
        sys.exit(f"no GGUF files of 16 MiB or more in {' '.join(paths)}")
    return files


class Target:
    def __init__(self, name, files, block):
        self.name = name
        self.block = block
        self.fds = []
        self.sizes = []
        for f in files:
            try:
                fd = os.open(f, os.O_RDONLY | os.O_DIRECT)
            except OSError as e:
                sys.exit(f"cannot open {f} with O_DIRECT: {e}")
            self.fds.append(fd)
            self.sizes.append(os.fstat(fd).st_size)
        self.total = sum(self.sizes)

    def random_block(self, rng):
        x = rng.randrange(0, self.total - self.block)
        for fd, size in zip(self.fds, self.sizes):
            if x < size - self.block:
                return fd, x & ~4095
            x -= size
        return self.fds[0], 0


def run(targets_threads, seconds):
    """targets_threads: [(target, n_threads)]; returns {name: (bytes, [latencies])}"""
    stop = threading.Event()
    results = {t.name: [0, []] for t, _ in targets_threads}
    lock = threading.Lock()

    def worker(t, seed):
        rng = random.Random(seed)
        buf = mmap.mmap(-1, t.block)  # page aligned, as O_DIRECT needs
        n = 0
        lat = []
        while not stop.is_set():
            fd, off = t.random_block(rng)
            t0 = time.perf_counter()
            got = os.preadv(fd, [buf], off)
            lat.append(time.perf_counter() - t0)
            n += got
        with lock:
            results[t.name][0] += n
            results[t.name][1].extend(lat)

    threads = []
    seed = 1
    for t, k in targets_threads:
        for _ in range(k):
            threads.append(threading.Thread(target=worker, args=(t, seed), daemon=True))
            seed += 1
    t0 = time.perf_counter()
    for th in threads:
        th.start()
    time.sleep(seconds)
    stop.set()
    for th in threads:
        th.join()
    dt = time.perf_counter() - t0
    return {name: (b / dt, lat) for name, (b, lat) in results.items()}


def fmt(bps, lat):
    if not lat:
        return "      -"
    lat = sorted(lat)
    p50 = lat[len(lat) // 2] * 1000
    p99 = lat[min(len(lat) - 1, int(len(lat) * 0.99))] * 1000
    return f"{bps / 2**20:7.0f} MiB/s  (latency p50 {p50:5.2f} ms, p99 {p99:6.2f} ms)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, nargs="+", help="the model on the main drive (folder or GGUF files)")
    ap.add_argument("--b", nargs="+", help="the copy on the second drive (folder or GGUF files)")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--qd", default="1,2,4,8", help="reads in flight to test (default 1,2,4,8)")
    ap.add_argument("--block-kib", type=int, default=256)
    args = ap.parse_args()
    block = args.block_kib * 1024
    qds = [int(x) for x in args.qd.split(",")]

    a = Target("A", gguf_files(args.a), block)
    b = Target("B", gguf_files(args.b), block) if args.b else None
    print(f"A: {' '.join(args.a)} ({a.total / 2**30:.1f} GiB in {len(a.fds)} file(s))")
    if b:
        print(f"B: {' '.join(args.b)} ({b.total / 2**30:.1f} GiB in {len(b.fds)} file(s))")
    print(f"random {args.block_kib} KiB O_DIRECT reads, {args.seconds:g} s per measurement\n")

    best = {}
    for name, t in (("A", a), ("B", b)):
        if t is None:
            continue
        for qd in qds:
            r = run([(t, qd)], args.seconds)[t.name]
            best[name] = max(best.get(name, 0), r[0])
            print(f"{name} alone, {qd} in flight: {fmt(*r)}")
        print()

    if b:
        for qa, qb in [(4, 2), (6, 2), (4, 4), (8, 4)]:
            r = run([(a, qa), (b, qb)], args.seconds)
            tot = r["A"][0] + r["B"][0]
            print(f"both, A {qa} + B {qb} in flight: A {r['A'][0] / 2**20:5.0f} + B {r['B'][0] / 2**20:5.0f} = "
                  f"{tot / 2**20:5.0f} MiB/s  ({tot / best['A']:.2f}x A alone at its best)")
            best["both"] = max(best.get("both", 0), tot)
        gain = best["both"] / best["A"]
        print()
        if gain >= 1.35:
            verdict = "the drives add up: a copy on B (--moe-mirror) should speed up decoding"
        elif gain >= 1.15:
            verdict = "a modest gain: --moe-mirror may help a little, the bench rows will tell"
        else:
            verdict = "they share a bottleneck: a copy on B will not help"
        print(f"verdict: both together {gain:.2f}x A alone; {verdict}")


if __name__ == "__main__":
    main()
