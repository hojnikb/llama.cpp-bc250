#!/usr/bin/env bash
# fn-rev41-test.sh - rev 41 on the board: NemoChonk-Nano-95B-A7B only (~2.5 h)
#
#   ./fn-rev41-test.sh                    # FN_NEMOCHONK=/path/...-00001-of-00002.gguf if it is not in the HF cache or ~/models
#   FN_PARTS="speed" ./fn-rev41-test.sh   # only the server rows; "long" the long prompts, "kv" K/V types, "chat" second turns, "kl"
#   FN_DROP_CACHES=1 ./fn-rev41-test.sh   # drop the page cache and compact memory first (root or passwordless sudo)
#
# fn-bench.sh rev41, through fn-cache-test.sh. Every row reads the USB copy when there is one, as Studio does.
# The prompt room is on by default for NemoChonk now (rev 40.3: balanced -16%, quality -21% a token, no row under 950 MiB).
# New: --moe-layer-major 1 takes a whole prompt (up to 16384 tokens) through one layer after the other, reads every expert
# once instead of once per 4096 tokens, and reads the next layer while the GPU computes; it needs smaller compute buffers
# too. The kv part tries q4_0 K/V, 256k of context and mainline's K/V file. FN_PARTS="speed long kv chat kl": all.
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
echo "== parts: ${FN_PARTS:-speed long kl}"
echo "== CPU governor: $(fn_cpu_gov_info)"
export FN_CPU_GOV=0 # no governor rows in this test
rc=0
FN_BENCH_MODE=rev41 "$here/fn-cache-test.sh" || rc=$?
exit $rc
