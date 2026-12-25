#!/usr/bin/env bash
# fn-quant-test.sh - two quants of NemoChonk-Nano-95B-A7B against each other: Omko's IQ3_XXS and ISTA-DASLab's IQ3_S (~1 h 15 min)
#
#   ./fn-quant-test.sh                      # finds the files in the HF cache or ~/models
#   FN_PARTS="speed long" ./fn-quant-test.sh   # only some parts, see below
#   FN_DROP_CACHES=1 ./fn-quant-test.sh     # drop the page cache and compact memory first (root or passwordless sudo)
#
#   hf download ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf
#
# Parts (default: all):
#   speed  quality and balanced, two rows a file in the order A B B A, so a slow spell of the disk does not hit one file only
#   long   a ~9,500-token prompt at 64k, one row a file
#   tasks  12 everyday requests with checked answers (tool calls, code, logs, JSON), quality preset. FN_TASK_EFFORT=high: slower
#   kl     KLD and top-1 against Q4 with the router's own experts: the quant alone, quality and balanced, on two texts
#
# FN_OMKO=FILE, FN_ISTA=FILE (any two files work, FN_NAME_A / FN_NAME_B name them), FN_NEMOCHONK=FILE (Q4, first shard, for kl).
# The USB copy is used only if both files have one there (<drive>/models), otherwise by neither.
# fn-bench.sh quants, through fn-cache-test.sh. Close the browser first; a text console (Ctrl+Alt+F3) frees ~0.5 GiB more.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
. "$here/fn-common.sh"
parts=${FN_PARTS:-speed long tasks kl}
om=${FN_OMKO:-$(fn_find_model '*NemoChonk*Nano*OM-IQ3_XXS*.gguf')}
[ -n "$om" ] && [ -f "$om" ] || { echo "Omko's IQ3_XXS not found${om:+: $om}; FN_OMKO=/path/to/NemoChonk-...-OM-IQ3_XXS-41.4GB.gguf"; exit 1; }
is=${FN_ISTA:-$(fn_find_model 'NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf')}
[ -n "$is" ] || is=$(fn_find_model 'ista-iq3s.gguf')
[ -n "$is" ] && [ -f "$is" ] || { echo "ISTA's IQ3_S not found${is:+: $is}; FN_ISTA=/path/to/NemoChonk-...-GSQ-RCO-IQ3_S.gguf"; exit 1; }
[ "$(readlink -f "$om")" != "$(readlink -f "$is")" ] || { echo "FN_OMKO and FN_ISTA are the same file: $om"; exit 1; }
size=$(stat -L -c %s "$is")
case "$(basename "$is")" in
    *GSQ-RCO-IQ3_S.gguf|ista-iq3s.gguf) [ "$size" = 39965122144 ] || { echo "$is has $size bytes, not 39965122144: is the download complete?"
                                         [ "${FN_ANY_SIZE:-0}" = 1 ] || exit 1; } ;;
esac
nc=${FN_NEMOCHONK:-$(fn_find_model '*NemoChonk*Nano*-00001-of-*.gguf')}
if [[ " $parts " == *" kl "* ]] && { [ -z "$nc" ] || [ ! -f "$nc" ]; }; then
    echo "the Q4 file (KLD reference) was not found; FN_NEMOCHONK=/path/...-00001-of-00002.gguf, or FN_PARTS=\"speed long tasks\""; exit 1
fi
export FN_NEMOCHONK=$nc FN_OMKO=$om FN_ISTA=$is FN_PARTS=$parts FLASHNEXT=$om
cd "$here"
echo "== A: $om"
echo "== B: $is"
[[ " $parts " == *" kl "* ]] && echo "== KLD reference: $nc"
echo "== parts: $parts"
export FN_CPU_GOV=0 # no governor rows in this test
rc=0
FN_BENCH_MODE=quants "$here/fn-cache-test.sh" || rc=$?
exit $rc
