#!/usr/bin/env bash
# fn-rev40-test.sh - rev 40 on the board: NemoChonk-Nano-95B-A7B only (~2.5 h)
#
#   ./fn-rev40-test.sh                    # FN_NEMOCHONK=/path/...-00001-of-00002.gguf if it is not in the HF cache or ~/models
#   FN_PARTS="speed" ./fn-rev40-test.sh   # only the server rows; "long" the long prompts and 128k, "kl" the fixed-text runs
#
# fn-bench.sh rev40, through fn-cache-test.sh. Every row reads the USB copy (<drive>/models/<the shards>) when there is
# one, as Studio does. New in rev 40: --moe-prompt-room on, an opt-in experiment. A prompt ubatch needs ~0.6 GiB more
# compute buffers than decoding (more at a longer context); with the room on they are freed after each prompt and the
# expert cache grows into that memory while decoding, giving it back before the next prompt. The rows compare it against
# the plain cache (balanced, quality, balanced at Studio's 64k, long prompts at 32k and 128k) and add candidates:
# quality with read-ahead 1, fast with substitution routing, Studio's sampling on the GPU (-bs), "quality-lite" (KL).
# The 128k rows take ~16,000-token prompts (FN_128K_SENTENCES=1300; ~4 min a prompt). Close the browser first.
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
FN_BENCH_MODE=rev40 "$here/fn-cache-test.sh" || rc=$?
exit $rc
