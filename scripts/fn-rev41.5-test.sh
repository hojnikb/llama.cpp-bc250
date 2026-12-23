#!/usr/bin/env bash
# fn-rev41.5-test.sh - the default warm start and the memory with MTP drafts, NemoChonk-Nano-95B-A7B, Omko's IQ3_XXS (~15 min)
#
#   ./fn-rev41.5-test.sh                      # finds the models in the HF cache or ~/models
#   FN_PARTS="start" ./fn-rev41.5-test.sh     # only some parts, see below
#   FN_DROP_CACHES=1 ./fn-rev41.5-test.sh     # drop the page cache and compact memory first (root or passwordless sudo)
#
# Parts (default: start mtp):
#   start  the first reply after a start, without the warm start and with the default
#   mtp    1 and 2 drafts in balanced and quality: the rows that ran out of memory in rev 41.4
#   ops    GPU time per operation, one more balanced row (not run by default)
#   kl     the KLD rows of rev 41.4 (not run by default)
#
# FN_OMKO=FILE and FN_NEMOCHONK=FILE (Q4, first shard; only for the KLD reference) if they are not found.
# fn-bench.sh rev415, through fn-cache-test.sh. Close the browser first; a text console (Ctrl+Alt+F3) frees ~0.5 GiB more.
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
echo "== parts: ${FN_PARTS:-start mtp}"
echo "== CPU governor: $(fn_cpu_gov_info)"
export FN_CPU_GOV=0 # no governor rows in this test
rc=0
FN_BENCH_MODE=rev415 "$here/fn-cache-test.sh" || rc=$?
exit $rc
