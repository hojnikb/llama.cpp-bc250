#!/usr/bin/env bash
# fn-rev40.3-test.sh - rev 40.3 on the board: NemoChonk-Nano-95B-A7B only (~2.5 h)
#
#   ./fn-rev40.3-test.sh                    # FN_NEMOCHONK=/path/...-00001-of-00002.gguf if it is not in the HF cache or ~/models
#   FN_PARTS="speed" ./fn-rev40.3-test.sh   # only the server rows; "long" the long prompts, "chat" second turns, "kl" fixed text
#   FN_DROP_CACHES=1 ./fn-rev40.3-test.sh   # drop the page cache and compact memory first (root or passwordless sudo)
#
# fn-bench.sh rev403, through fn-cache-test.sh. Every row reads the USB copy when there is one, as Studio does.
# Rev 40.2's --moe-prompt-room made decoding 12-25% faster but three long-prompt rows went under the watchdog's 700 MiB
# (~200 MiB more than the room accounted for). Rev 40.3 keeps an adaptive margin for prompts, and with the room on
# lifts NemoChonk's context cap to 64k and takes prompts 4096 tokens at a time (rev 40.2: 94 tok/s against 67). The
# indexer scores 512 query tokens at a time in every row (less memory at long contexts, the same keys). A "chat" part
# checks second turns: how much of the chat the server processes again. FN_PARTS="speed long chat kl" adds the KL runs.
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
FN_BENCH_MODE=rev403 "$here/fn-cache-test.sh" || rc=$?
exit $rc
