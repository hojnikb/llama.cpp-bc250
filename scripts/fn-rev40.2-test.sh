#!/usr/bin/env bash
# fn-rev40.2-test.sh - rev 40.2 on the board: NemoChonk-Nano-95B-A7B only (~1.5 h)
#
#   ./fn-rev40.2-test.sh                    # FN_NEMOCHONK=/path/...-00001-of-00002.gguf if it is not in the HF cache or ~/models
#   FN_PARTS="speed" ./fn-rev40.2-test.sh   # only the server rows; "long" the long prompts, "kl" the fixed-text runs
#   FN_DROP_CACHES=1 ./fn-rev40.2-test.sh   # drop the page cache and compact memory first (root or passwordless sudo)
#
# fn-bench.sh rev402, through fn-cache-test.sh. Every row reads the USB copy when there is one, as Studio does.
# Rev 40.2 reworks --moe-prompt-room (still opt-in). Rev 40.1 gave back the whole room (~2 GiB) before every prompt,
# dropped the slots grown last (the experts decoding used most recently) and stalled a decode step for each regrow:
# quality got 13% faster, long prompts with short replies 9-23% slower. Now the cache gives back exactly what the
# compute buffers are about to grow by, moves the most valuable experts out of the dropped slots first, and the
# monitor allocates growth ahead. The long rows add 256-token replies. FN_PARTS="speed long kl" adds the KL runs.
# Close the browser first; a text console (Ctrl+Alt+F3) frees ~0.9 GiB more.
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
FN_BENCH_MODE=rev402 "$here/fn-cache-test.sh" || rc=$?
exit $rc
