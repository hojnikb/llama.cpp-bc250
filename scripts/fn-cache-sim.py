#!/usr/bin/env python3
# flashnext: replays a recorded expert routing trace (LLAMA_MOE_CACHE_TRACE, written by fn-bench.sh flashnext) through
# copies of the expert cache and reports the decode misses per token of other policies and sizes:
#   python3 fn-cache-sim.py TRACE [--mib N | --log SERVER.log] [--skip TOKENS]
# Policies: the engine's ClassLRU (recency x frequency classes, CRF half-life 128 tokens) at other sizes and half-lives,
# plain LRU, cache-aware routing (FLASHNEXT_CACHE_AWARE_RANK) and Belady's optimum (evicts the expert used again
# last, needs the future: the upper bound for any replacement policy at this size).
# The ClassLRU, trace reader and slot sizing come from llama.cpp's scripts/moe-cache-tune.py (next to this file).

import argparse
import heapq
import importlib.util
import math
import os
import re
import sys

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("moe_cache_tune", os.path.join(here, "moe-cache-tune.py"))
mct = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mct)

DECODE_MAX = 8  # ubatches of up to 8 tokens count as decoding (llama_moe_cache: "ubatch <= 8")


def class_lru(half_life):
    n_class = int(math.log2(1.0 / (1.0 - 2.0 ** (-1.0 / half_life)))) + 1

    class C(mct.ClassLRU):
        N_CLASS = n_class
        CRF_HALF_LIFE = float(half_life)
    return C


class AwareLRU(mct.ClassLRU):
    """ClassLRU with cache-aware routing: an uncached expert that no token selects below keep_rank is not loaded"""
    keep_rank = 0
    skipped = 0

    def plan(self, il, ids, n_used, n_zero, n_cpu):
        n_tokens = len(ids) // n_used
        if self.keep_rank <= 0 or n_tokens > DECODE_MAX:
            return super().plan(il, ids, n_used, n_zero, n_cpu)
        must = {ids[t * n_used + k] for t in range(n_tokens) for k in range(min(self.keep_rank, n_used))}
        slots = self.slot_map[il]
        keep = []
        for t in range(n_tokens):
            for k in range(n_used):
                e = ids[t * n_used + k]
                if slots[e] < self.n_slots or e in must:
                    keep.append(e)
                else:
                    self.skipped += 1
                    self.use(il, il * self.n_expert + e)  # the engine still counts its use
                    keep.append(ids[t * n_used])          # stands in for it: the token's top-1, selected anyway
        return super().plan(il, keep, n_used, n_zero, n_cpu)


class LRU:
    def __init__(self, layers, n_expert, n_slots):
        self.n_expert, self.n_slots = n_expert, n_slots
        self.cached = {}  # key -> last use (insertion order is irrelevant)
        self.t = 0

    def plan(self, il, ids, n_used, n_zero, n_cpu):
        self.t += 1
        uniq = list(dict.fromkeys(ids))
        keys = [il * self.n_expert + e for e in uniq]
        sel = set(keys)
        miss = 0
        for k in keys:
            if k in self.cached:
                self.cached[k] = self.t
            else:
                miss += 1
                if len(self.cached) >= self.n_slots:
                    victim = min((k2 for k2 in self.cached if k2 not in sel), key=self.cached.get)
                    del self.cached[victim]
                self.cached[k] = self.t
        return miss, 0


def belady(records, groups, group_of, n_slots_of_group):
    """decode misses per group with the optimal replacement (farthest next use), same planning order as the engine"""
    # next use of every (record, key)
    seq = []
    for idx, (il, n_used, ids) in enumerate(records):
        seq.append((il, [il * groups[group_of[il]].n_expert + e for e in dict.fromkeys(ids)]))
    nxt_of = [None] * len(seq)
    last = {}
    for idx in range(len(seq) - 1, -1, -1):
        il, keys = seq[idx]
        nxt_of[idx] = [last.get(k, math.inf) for k in keys]
        for k in keys:
            last[k] = idx
    state = {}
    misses = [0] * len(seq)
    for idx, (il, keys) in enumerate(seq):
        g = group_of[il]
        n_slots = n_slots_of_group[g]
        if n_slots == 0:
            continue
        cached, heap, nu = state.setdefault(g, (set(), [], {}))
        sel = set(keys)
        for k, n in zip(keys, nxt_of[idx]):
            if k not in cached:
                misses[idx] += 1
                if len(cached) >= n_slots:
                    held = []
                    while True:
                        negn, k2 = heapq.heappop(heap)
                        if k2 in cached and nu[k2] == -negn:
                            if k2 in sel:
                                held.append((negn, k2))
                                continue
                            cached.discard(k2)
                            break
                    for h in held:
                        heapq.heappush(heap, h)
                cached.add(k)
            nu[k] = n
            heapq.heappush(heap, (-n, k))
    return misses


def run(trace, size_mib, factory, skip_tokens, setup=None):
    n_layer, n_expert_used, groups, records = trace
    caches, group_of = [], {}
    for ig, g in enumerate(groups):
        n = mct.n_slots_of(g, size_mib, 0, n_expert_used)
        c = factory(g.layers, g.n_expert, n) if n > 0 else None
        if c is not None and setup:
            setup(c)
        caches.append(c)
        group_of.update((il, ig) for il in g.layers)
    first = min(il for il, _, _ in records)
    seen = tokens = miss = sel = 0
    for il, n_used, ids in records:
        n_tokens = len(ids) // n_used
        if il == first:
            seen += n_tokens
            if seen > skip_tokens and n_tokens <= DECODE_MAX:
                tokens += n_tokens
        c = caches[group_of[il]]
        if c is None or n_tokens > mct.MAX_BATCH:
            continue  # prompt batches are served from the cache and the mapping, they do not plan
        m, _ = c.plan(il, list(ids), n_used, 0, lambda n: 0)
        if seen > skip_tokens and n_tokens <= DECODE_MAX:
            miss += m
            sel += len(set(ids))
    skipped = sum(getattr(c, "skipped", 0) for c in caches if c is not None)
    return miss / max(tokens, 1), sel / max(tokens, 1), tokens, skipped


def main():
    ap = argparse.ArgumentParser(description="replays an expert routing trace through other expert cache policies")
    ap.add_argument("trace")
    ap.add_argument("--mib", type=float, help="expert cache size in MiB (default: from --log)")
    ap.add_argument("--log", help="server log with the 'MoE cache size = N MiB' line")
    ap.add_argument("--skip", type=int, default=0, help="tokens to replay before counting (warm-up)")
    a = ap.parse_args()
    mib = a.mib
    if mib is None and a.log:
        for line in open(a.log, errors="replace"):
            m = re.search(r"MoE cache size =\s*([\d.]+) MiB", line)
            if m:
                mib = float(m.group(1))
    if mib is None:
        sys.exit("give --mib or --log")
    trace = mct.read_trace(a.trace)
    n_layer, n_expert_used, groups, records = trace
    if not records:
        print("trace: no layer calls recorded (the cache held every expert, or the server stopped early)")
        return
    print(f"trace: {len(records)} layer calls, {mct.trace_tokens(trace)} tokens, {n_layer} layers, "
          f"{n_expert_used} experts per token at most, cache {mib:.0f} MiB")

    rows = []
    base, sel, tokens, _ = run(trace, mib, mct.ClassLRU, a.skip)
    rows.append(("engine: ClassLRU, half-life 128", base, None))
    for f in (0.9, 1.1, 1.25, 1.5):
        m, *_ = run(trace, mib * f, mct.ClassLRU, a.skip)
        rows.append((f"engine policy, cache x{f}", m, None))
    for h in (32, 512, 2048, 8192):
        m, *_ = run(trace, mib, class_lru(h), a.skip)
        rows.append((f"ClassLRU, half-life {h}", m, None))
    m, *_ = run(trace, mib, LRU, a.skip)
    rows.append(("plain LRU", m, None))
    for r in (2, 3, 4, 5):
        def setup(c, r=r):
            c.keep_rank = r
        m, _, _, skipped = run(trace, mib, AwareLRU, a.skip, setup)
        rows.append((f"cache-aware, keeps the first {r} (FLASHNEXT_CACHE_AWARE_RANK={r})", m, skipped / max(tokens, 1)))

    # Belady at the same size
    group_of = {}
    for ig, g in enumerate(groups):
        group_of.update((il, ig) for il in g.layers)
    dec = [(il, n_used, ids) for il, n_used, ids in records if len(ids) // n_used <= mct.MAX_BATCH]
    n_slots = [mct.n_slots_of(g, mib, 0, n_expert_used) for g in groups]
    bm = belady(dec, groups, group_of, n_slots)
    first = min(il for il, _, _ in records)
    seen = btoks = bmiss = 0
    for (il, n_used, ids), m in zip(dec, bm):
        n_t = len(ids) // n_used
        if il == first:
            seen += n_t
            if seen > a.skip and n_t <= DECODE_MAX:
                btoks += n_t
        if seen > a.skip and n_t <= DECODE_MAX:
            bmiss += m
    rows.append(("Belady (optimal replacement, needs the future)", bmiss / max(btoks, 1), None))

    print(f"decode: {tokens} tokens, {sel:.1f} distinct selected experts per token")
    print(f"{'policy':62s} {'misses/token':>13s} {'hit rate':>9s} {'vs engine':>10s} {'not loaded/token':>17s}")
    for name, m, skipped in rows:
        hit = 100.0 * (1.0 - m / sel) if sel else 0.0
        extra = f"{skipped:17.2f}" if skipped is not None else ""
        print(f"{name:62s} {m:13.2f} {hit:8.1f}% {100.0 * (m - base) / base:+9.1f}% {extra}")


if __name__ == "__main__":
    main()
