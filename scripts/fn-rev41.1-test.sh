#!/usr/bin/env bash
# fn-rev41.1-test.sh - rev 41.1 on the board: NemoChonk-Nano-95B-A7B only (~50 min)
#
#   ./fn-rev41.1-test.sh                    # FN_NEMOCHONK=/path/...-00001-of-00002.gguf if it is not in the HF cache or ~/models
#   FN_PARTS="long" ./fn-rev41.1-test.sh    # "long" layer-major prompts, "kv" q4_0 K/V and recall, "chat" second turns,
#                                           # "ahead" the read-ahead experiment, "kl" the fixed text (+20 min, not in the default)
#   FN_DROP_CACHES=1 ./fn-rev41.1-test.sh   # drop the page cache and compact memory first (root or passwordless sudo)
#
# fn-bench.sh rev411, through fn-cache-test.sh. It repeats what rev 41 ran out of memory in: layer-major prompts at 32k, 64k,
# 128k and 256k. The read-ahead is off by default now and tested last. Layer-major becomes NemoChonk's default if its rows
# keep about 900 MiB available.
# Close the browser first; a text console (Ctrl+Alt+F3) frees ~0.5 GiB more.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
. "$here/fn-common.sh"
nc=${FN_NEMOCHONK:-$(fn_find_model '*NemoChonk*Nano*-00001-of-*.gguf')}
[ -n "$nc" ] || nc=$(fn_find_model '*NemoChonk*Nano*.gguf')
[ -n "$nc" ] || { echo "NemoChonk-Nano not found; FN_NEMOCHONK=/path/...-00001-of-00002.gguf"; exit 1; }
export FN_NEMOCHONK=$nc FLASHNEXT=$nc
cd "$here"
echo "== NemoChonk: $nc"
echo "== parts: ${FN_PARTS:-long kv chat ahead}"
echo "== CPU governor: $(fn_cpu_gov_info)"
export FN_CPU_GOV=0 # no governor rows in this test
rc=0
FN_BENCH_MODE=rev411 "$here/fn-cache-test.sh" || rc=$?
exit $rc
