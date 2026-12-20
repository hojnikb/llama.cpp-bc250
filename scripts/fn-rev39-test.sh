#!/usr/bin/env bash
# fn-rev39-test.sh - rev 39 on the board: NemoChonk-Nano-95B-A7B only (~2 h)
#
#   ./fn-rev39-test.sh                    # FN_NEMOCHONK=/path/...-00001-of-00002.gguf if it is not in the HF cache or ~/models
#   FN_PARTS="kl" ./fn-rev39-test.sh      # only the fixed-text runs (speed + KL, ~1 h); "speed" only the server rows
#
# fn-bench.sh rev39, through fn-cache-test.sh. The rows read the USB copy (<drive>/models/<the shards>) when there is
# one, as Studio does. Server rows (a warm-up and 3 timed requests): balanced (also without the copy and with the rev
# 38 read-ahead), quality (read-ahead 2 by default now; -ra0 is rev 38.1's), quality-exact, fast, Studio's sampling
# with the new and the old top-p, a long prompt. Then fixed-text runs, 2 x 512 tokens one at a time: the KL divergence
# against the exact run, and the decode speed on the same tokens every time (the server rows' replies differ).
# Close the browser and other big programs first.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
. "$here/fn-common.sh"
nc=${FN_NEMOCHONK:-$(fn_find_model '*NemoChonk*Nano*-00001-of-*.gguf')}
[ -n "$nc" ] || nc=$(fn_find_model '*NemoChonk*Nano*.gguf')
[ -n "$nc" ] || { echo "NemoChonk-Nano not found; FN_NEMOCHONK=/path/...-00001-of-00002.gguf"; exit 1; }
export FN_NEMOCHONK=$nc FLASHNEXT=$nc
cd "$here"
echo "== NemoChonk: $nc"
echo "== parts: ${FN_PARTS:-speed kl}"
echo "== CPU governor: $(fn_cpu_gov_info)"
export FN_CPU_GOV=0 # no governor rows in this test
rc=0
FN_BENCH_MODE=rev39 "$here/fn-cache-test.sh" || rc=$?
exit $rc
