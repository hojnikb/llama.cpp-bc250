#!/usr/bin/env bash
# fn-rev40.1-test.sh - rev 40.1 on the board: NemoChonk-Nano-95B-A7B only (~1.5 h)
#
#   ./fn-rev40.1-test.sh                    # FN_NEMOCHONK=/path/...-00001-of-00002.gguf if it is not in the HF cache or ~/models
#   FN_PARTS="speed" ./fn-rev40.1-test.sh   # only the server rows; "long" the long prompts, "kl" the fixed-text runs
#   FN_DROP_CACHES=1 ./fn-rev40.1-test.sh   # drop the page cache and compact memory first (root or passwordless sudo)
#
# fn-bench.sh rev401, through fn-cache-test.sh. Every row reads the USB copy when there is one, as Studio does.
# Rev 40.1 fixes --moe-prompt-room (still opt-in): rev 40's bigger cache made a bank larger than the 4 GiB one GPU op
# may read, so every decode step ran its experts on the CPU (1.9 tok/s); it also measured the room on an empty context
# and grew the cache during long prompts until the watchdog killed it. The rows compare it against the plain cache
# (balanced, quality, Studio's sampling, a 9,500-token prompt at 32k, a 16,000-token prompt at 128k) and check the new
# fast default (substitution routing). Close the browser first.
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
FN_BENCH_MODE=rev401 "$here/fn-cache-test.sh" || rc=$?
exit $rc
