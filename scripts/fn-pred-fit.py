#!/usr/bin/env python3
"""fn-pred-fit.py - fit the read-ahead predictor of llama.cpp-bc250 rev 30 (--moe-predictor).

While decoding, the expert cache guesses the experts of layer l+1 from layer l's MoE input x_l, and reads the
uncached ones from disk while layer l computes. Without a predictor the guess is the next layer's router applied
to x_l: top-k of W_{l+1} x_l. This fits, per layer, P_l = W_{l+1}^T + M with a ridge correction M such that
x_l P_l ~ W_{l+1} x_{l+1}, the logits layer l+1 actually computes (after AIEngineOnSmallUniMem's S15/S17 predictor).

    python3 fn-pred-fit.py DUMP_DIR --out FILE.fnpred [--name NAME] [--lams 0.01,0.03,0.1,0.3,1,3]

DUMP_DIR holds moe-inputs.bin and router.bin, written by llama-server with FLASHNEXT_PRED_DUMP=DUMP_DIR
(fn-pred-calibrate.sh does all of it). Needs numpy (Arch/CachyOS: sudo pacman -S python-numpy).

The last --test share of the tokens is held out. Per layer and in total it reports, for the next layer's router
(R0) and the fitted predictor:
  top2-in-top6  share of the 2 best guesses that are among the true top 6 (balanced reads 2 ahead; Dynamic K 3..6)
  top4-in-top8  the same for 4 guesses and 8 experts (quality)
  prec@10       share of the 10 best guesses among the true top 10
The lambda with the best mean top2-in-top6 is refitted on all tokens and written to --out.
"""
import argparse
import os
import struct
import sys
import time

try:
    import numpy as np
except ImportError:
    sys.exit("fn-pred-fit.py needs numpy: sudo pacman -S python-numpy (or: pip install --user numpy)")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("dump")
ap.add_argument("--out", help="predictor file to write (FNPR); nothing is written without it")
ap.add_argument("--name", default="", help="model name stored in the file (shown when it is loaded)")
ap.add_argument("--lams", default="0.01,0.03,0.1,0.3,1,3")
ap.add_argument("--test", type=float, default=0.2, help="share of the tokens held out (the last ones)")
ap.add_argument("--max-tokens", type=int, default=40000, help="at most this many tokens per layer (the last ones)")
ap.add_argument("--min-gain", type=float, default=0.0,
                help="write the file only if the fitted top2-in-top6 beats the router's by this much (0 = if not worse)")
a = ap.parse_args()

t0 = time.time()

# ---- router weights
router = {}
with open(os.path.join(a.dump, "router.bin"), "rb") as f:
    while True:
        h = f.read(12)
        if len(h) < 12:
            break
        il, ne_x, ne = struct.unpack("<iii", h)
        w = np.frombuffer(f.read(4 * ne_x * ne), dtype=np.float32).reshape(ne_x, ne)
        router[il] = w
if not router:
    sys.exit("no router weights in %s/router.bin" % a.dump)

# ---- MoE inputs: index the records, then gather per layer
path = os.path.join(a.dump, "moe-inputs.bin")
size = os.path.getsize(path)
mm = np.memmap(path, dtype=np.uint8, mode="r")
if bytes(mm[:4]) != b"FNPD" or struct.unpack("<I", bytes(mm[4:8]))[0] != 1:
    sys.exit("%s is not a predictor dump (FNPD v1)" % path)
recs = {}  # layer -> {ubatch: (offset, n_tokens)}
n_embd = None
off = 8
while off + 20 <= size:
    seq, il, nt, ne = struct.unpack("<qiii", bytes(mm[off:off + 20]))
    off += 20
    nbytes = 2 * nt * ne
    if off + nbytes > size:
        break  # a record cut off at the end
    n_embd = ne if n_embd is None else n_embd
    recs.setdefault(il, {})[seq] = (off, nt)
    off += nbytes
layers = sorted(recs)
print("dump: %.1f MiB, %d layers, n_embd %s, %d routers (%.1f s)" % (size / 2**20, len(layers), n_embd, len(router), time.time() - t0),
      flush=True)


def gather(il, seqs):
    parts = []
    for s in seqs:
        o, nt = recs[il][s]
        parts.append(np.frombuffer(mm, dtype=np.float16, count=nt * n_embd, offset=o).reshape(nt, n_embd))
    return np.concatenate(parts).astype(np.float32) if parts else np.zeros((0, n_embd), np.float32)


def topk(scores, k):
    return np.argpartition(-scores, k, axis=1)[:, :k]


def hits(pred_scores, true_scores, kp, kt):
    """share of the kp best guesses among the kt true best"""
    p = topk(pred_scores, kp)
    t = topk(true_scores, kt)
    return float((p[:, :, None] == t[:, None, :]).any(axis=2).mean())


METRICS = (("top2-in-top6", 2, 6), ("top4-in-top8", 4, 8), ("prec@10", 10, 10))
lams = [float(x) for x in a.lams.split(",")]
tot = {k: {"R0": []} | {lam: [] for lam in lams} for k, _, _ in METRICS}
fit_layers = []
for il in layers:
    nxt = il + 1
    if nxt not in recs or nxt not in router:
        continue
    seqs = sorted(s for s in recs[il] if s in recs[nxt] and recs[il][s][1] == recs[nxt][s][1])
    if not seqs:
        continue
    X = gather(il, seqs)
    Y = gather(nxt, seqs)
    if len(X) > a.max_tokens:
        X, Y = X[-a.max_tokens:], Y[-a.max_tokens:]
    n = len(X)
    ntest = max(1, int(n * a.test))
    if n - ntest < 64:
        print("layer %2d: only %d tokens, skipped" % (il, n))
        continue
    W = router[nxt].astype(np.float64)  # E x H
    E = W.shape[0]
    Z = Y.astype(np.float64) @ W.T       # true logits of layer il+1
    Xd = X.astype(np.float64)
    Xtr, Xte, Ztr, Zte = Xd[:-ntest], Xd[-ntest:], Z[:-ntest], Z[-ntest:]
    G = Xtr.T @ Xtr
    B = Xtr.T @ (Ztr - Xtr @ W.T)
    tr = np.trace(G) / G.shape[0]
    r0 = Xte @ W.T
    res = {}
    for name, kp, kt in METRICS:
        res[(name, "R0")] = hits(r0, Zte, kp, min(kt, E - 1))
    # one eigendecomposition per layer serves every lambda: (G + l I)^-1 B = Q diag(1/(e + l)) Q^T B
    ev, Q = np.linalg.eigh(G)
    QtB = Q.T @ B
    XteQ = Xte @ Q
    for lam in lams:
        s = r0 + XteQ @ (QtB / (ev + lam * tr)[:, None])
        for name, kp, kt in METRICS:
            res[(name, lam)] = hits(s, Zte, kp, min(kt, E - 1))
    for name, _, _ in METRICS:
        tot[name]["R0"].append(res[(name, "R0")])
        for lam in lams:
            tot[name][lam].append(res[(name, lam)])
    best = max(lams, key=lambda x: res[("top2-in-top6", x)])
    print("layer %2d->%2d (%5d tokens): top2-in-top6 R0 %.3f fitted %.3f (lambda %g), prec@10 R0 %.3f fitted %.3f" % (
        il, nxt, n, res[("top2-in-top6", "R0")], res[("top2-in-top6", best)], best, res[("prec@10", "R0")], res[("prec@10", best)]),
        flush=True)
    fit_layers.append((il, seqs))

if not fit_layers:
    sys.exit("no layer pairs with data: was the dump made in NVMe mode with FLASHNEXT_PRED_DUMP?")

lam = max(lams, key=lambda x: np.mean(tot["top2-in-top6"][x]))
print("\nmean over %d layers (held-out %.0f%% of the tokens):" % (len(fit_layers), 100 * a.test))
for name, _, _ in METRICS:
    print("  %-13s router %.4f   fitted %s" % (name, np.mean(tot[name]["R0"]),
                                             "  ".join("%g: %.4f" % (l, np.mean(tot[name][l])) for l in lams)))
gain = np.mean(tot["top2-in-top6"][lam]) - np.mean(tot["top2-in-top6"]["R0"])
print("best lambda %g: top2-in-top6 %+.4f against the router (%.1f s)" % (lam, gain, time.time() - t0), flush=True)

if not a.out:
    sys.exit(0)
if gain < a.min_gain:
    sys.exit("the fitted predictor is not better than the router by %g: no file written" % a.min_gain)

# ---- refit on all tokens and write: "FNPR", u32 version 1, n_pred, n_embd, n_expert, depth 1, name length, name,
# then per layer: u32 layer, F16 [n_expert][n_embd] (the ggml weight layout [n_embd, n_expert])
name = a.name.encode()[:4096]
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
tmp = a.out + ".tmp"
with open(tmp, "wb") as f:
    E = router[fit_layers[0][0] + 1].shape[0]
    f.write(b"FNPR" + struct.pack("<6I", 1, len(fit_layers), n_embd, E, 1, len(name)) + name)
    for il, seqs in fit_layers:
        X = gather(il, seqs)
        Y = gather(il + 1, seqs)
        if len(X) > a.max_tokens:
            X, Y = X[-a.max_tokens:], Y[-a.max_tokens:]
        W = router[il + 1].astype(np.float64)
        Xd = X.astype(np.float64)
        Z = Y.astype(np.float64) @ W.T
        G = Xd.T @ Xd
        M = np.linalg.solve(G + lam * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), Xd.T @ (Z - Xd @ W.T))
        P = (W.T + M).T.astype(np.float16)  # E x H
        f.write(struct.pack("<I", il))
        f.write(np.ascontiguousarray(P).tobytes())
os.replace(tmp, a.out)
print("wrote %s: %d layers, %.1f MiB (%.1f s)" % (a.out, len(fit_layers), os.path.getsize(a.out) / 2**20, time.time() - t0))
