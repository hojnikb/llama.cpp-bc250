#!/usr/bin/env python3
# Compare two llama-fn-dump files (reference, test) tensor by tensor in graph order.
# Prints rel L2 error per named tensor (averaged over tokens) and flags the first jump.
import struct, sys, math
from collections import OrderedDict

def load(path):
    recs = []
    with open(path, 'rb') as f:
        while True:
            h = f.read(4)
            if not h:
                break
            (n,) = struct.unpack('<I', h)
            name = f.read(n).decode()
            (tok,) = struct.unpack('<I', f.read(4))
            ne = struct.unpack('<4q', f.read(32))
            cnt = ne[0]*ne[1]*ne[2]*ne[3]
            data = struct.unpack('<%df' % cnt, f.read(4*cnt))
            recs.append((name, tok, data))
    return recs

def main():
    if len(sys.argv) < 3:
        print("usage: fn-dump-compare.py ref.bin test.bin [label]"); sys.exit(1)
    ref, tst = load(sys.argv[1]), load(sys.argv[2])
    label = sys.argv[3] if len(sys.argv) > 3 else sys.argv[2]
    # pair by (name, token, occurrence) so repeated names (loops) line up
    def key(recs):
        seen, out = {}, OrderedDict()
        for name, tok, d in recs:
            k = (name, tok); i = seen.get(k, 0); seen[k] = i + 1
            out[(name, tok, i)] = d
        return out
    R, T = key(ref), key(tst)
    per = OrderedDict()   # (name, occurrence) -> list of rel errors
    flips = [0, 0]        # expert ids that differ, expert ids compared
    worst = OrderedDict()
    missing = 0
    for k, a in R.items():
        b = T.get(k)
        if b is None or len(b) != len(a):
            missing += 1; continue
        num = sum((x - y)**2 for x, y in zip(a, b)); den = sum(x*x for x in a) or 1e-30
        mx = max(abs(x - y) for x, y in zip(a, b))
        rel = math.sqrt(num/den)
        if 'topk' in k[0]:
            flips[0] += sum(1 for x, y in zip(sorted(a), sorted(b)) if x != y) if len(a) else 0
            flips[1] += len(a)
        per.setdefault((k[0], k[2]), []).append(rel)
        worst[(k[0], k[2])] = max(worst.get((k[0], k[2]), 0.0), mx)
    print("# %s: %d tensors compared, %d unmatched" % (label, len(R) - missing, missing))
    print("%-28s %4s %12s %12s %12s" % ("tensor", "occ", "rel_l2_tok0", "rel_l2_mean", "max_abs"))
    first_flag = None
    lines = []
    for (name, occ), v in per.items():
        mean = sum(v)/len(v)
        flag = ""
        if mean > 1e-4 and first_flag is None:
            first_flag = (name, occ); flag = "  <-- first > 1e-4"
        lines.append("%-28s %4d %12.3e %12.3e %12.3e%s" % (name, occ, v[0], mean, worst[(name, occ)], flag))
    first = next(iter(per.items()))
    last = [(k, v) for k, v in per.items() if k[0].startswith('result_output')]
    print("summary %s: first tensor %s rel %.2e | first > 1e-4: %s | expert picks changed: %d of %d | logits rel %s" % (
        label, first[0][0], sum(first[1])/len(first[1]), "%s#%d" % first_flag if first_flag else "none",
        flips[0], flips[1], ("%.2e" % (sum(last[0][1])/len(last[0][1]))) if last else "n/a"))
    if '-v' in sys.argv:
        print("\n".join(lines))

main()
