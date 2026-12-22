#!/usr/bin/env bash
# fn-rev41.3-test.sh - four options for NemoChonk-Nano-95B-A7B with Omko's IQ3_XXS, no new build needed (~45 min)
#
#   ./fn-rev41.3-test.sh                      # finds the models in the HF cache or ~/models
#   FN_PARTS="quality kl" ./fn-rev41.3-test.sh  # only some parts, see below
#   FN_DROP_CACHES=1 ./fn-rev41.3-test.sh     # drop the page cache and compact memory first (root or passwordless sudo)
#
# Parts (default: all):
#   quality   read-ahead 3 and 4 instead of 2; 4-8 experts at 90% and 5-10 at 90% instead of 4-8 at 80%
#   balanced  route bias 0.5 instead of 1
#   warm      the first reply after a start, without and with --moe-warm on
#   kl        KLD, top-1 and fixed-text speed of the quality and balanced rows, against UD-Q4_K_XL with the router's own experts
#
# FN_OMKO=FILE and FN_NEMOCHONK=FILE (Q4, first shard; only for the KLD reference) if they are not found.
# fn-bench.sh rev413, through fn-cache-test.sh. Close the browser first; a text console (Ctrl+Alt+F3) frees ~0.5 GiB more.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
. "$here/fn-common.sh"
nc=${FN_NEMOCHONK:-$(fn_find_model '*NemoChonk*Nano*-00001-of-*.gguf')}
[ -n "$nc" ] || nc=$(fn_find_model '*NemoChonk*Nano*.gguf')
[ -n "$nc" ] || { echo "NemoChonk-Nano not found; FN_NEMOCHONK=/path/...-00001-of-00002.gguf"; exit 1; }
om=${FN_OMKO:-$(fn_find_model '*NemoChonk*Nano*OM-IQ3_XXS*.gguf')}
[ -n "$om" ] && [ -f "$om" ] || { echo "Omko's IQ3_XXS not found${om:+: $om}; FN_OMKO=/path/to/NemoChonk-...-OM-IQ3_XXS-41.4GB.gguf"; exit 1; }
export FN_NEMOCHONK=$nc FN_OMKO=$om FLASHNEXT=$nc
cd "$here"
echo "== NemoChonk Q4 (KLD reference): $nc"
echo "== Omko: $om"
echo "== parts: ${FN_PARTS:-quality balanced warm kl}"
echo "== CPU governor: $(fn_cpu_gov_info)"
export FN_CPU_GOV=0 # no governor rows in this test
rc=0
FN_BENCH_MODE=rev413 "$here/fn-cache-test.sh" || rc=$?
exit $rc
