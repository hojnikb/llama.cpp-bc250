#!/usr/bin/env bash
# fn-rev41.2-test.sh - rev 41.2 on the board: NemoChonk-Nano-95B-A7B, UD-Q4_K_XL and Omko's smaller quants
#                      (~1 h with one Omko file, ~1 h 20 min with both, ~35 min without)
#
#   hf download omko-ai/NemoChonk-Nano-95B-A7B-Preview-llama_cpp-GGUF NemoChonk-Nano-95B-A7B-Preview-llama_cpp-OM-IQ3_XXS-41.4GB.gguf
#   hf download omko-ai/NemoChonk-Nano-95B-A7B-Preview-llama_cpp-GGUF NemoChonk-Nano-95B-A7B-Preview-llama_cpp-OM-IQ1_M-25.4GB.gguf
#   ./fn-rev41.2-test.sh                    # finds them in the HF cache or ~/models; FN_OMKO=FILE[:FILE] otherwise
#   FN_PARTS="omko kl" ./fn-rev41.2-test.sh # "speed" new defaults, "long" 64k/128k/256k, "omko" its server rows, "kl" KLD and top-1
#   FN_DROP_CACHES=1 ./fn-rev41.2-test.sh   # drop the page cache and compact memory first (root or passwordless sudo)
#
# fn-bench.sh rev412, through fn-cache-test.sh. For a fair comparison copy the Omko files to <USB drive>/models/ too, next to
# the Q4 copy; without that, Q4 is measured a second time without its copy.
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
echo "== parts: ${FN_PARTS:-speed long omko kl}"
echo "== CPU governor: $(fn_cpu_gov_info)"
export FN_CPU_GOV=0 # no governor rows in this test
rc=0
FN_BENCH_MODE=rev412 "$here/fn-cache-test.sh" || rc=$?
exit $rc
