#!/usr/bin/env bash
# fn-rev33-test.sh - rev 33 (pinned readbacks) and the GPU replay on the board
#
#   ./fn-rev33-test.sh          # ~50 min
#
# fn-bench.sh rev33, through fn-cache-test.sh: balanced, quality and quality-exact with the rev 32 readbacks
# (FLASHNEXT_AUX=0) and the rev 33 ones, balanced and quality with the GPU replay too, then the KL divergence of
# quality-exact old / new / replay (must be identical) and with an F16 KV cache.
# Close the browser and other big programs first.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
. "$here/fn-common.sh"
model=${FLASHNEXT:-$(fn_find_model '*Flash-Next*.gguf')}
[ -n "$model" ] || { echo "Flash-Next not found; FLASHNEXT=/path/...-00001-of-0000N.gguf"; exit 1; }
export FLASHNEXT=$model
cd "$here"
echo "== model: $model"
echo "== CPU governor: $(fn_cpu_gov_info)"
export FN_CPU_GOV=${FN_CPU_GOV:-0} # no governor rows in this test
keep=
if [ "${FN_CPU_GOV:-1}" != 0 ] && [ -n "$(fn_cpu_gov)" ] && [ "$(fn_cpu_gov)" != performance ]; then
    if sudo -n true 2>/dev/null || { [ -t 0 ] && echo "== sudo, for the rows with the CPU governor 'performance' (Ctrl-C at the prompt: no such rows)" && sudo -v; }; then
        # keep sudo's timestamp fresh for the whole run (the rows come late)
        ( while sleep 60; do sudo -n -v 2>/dev/null || exit 0; done ) &
        keep=$!
    else
        echo "== no sudo: the CPU governor rows are skipped"
        export FN_CPU_GOV=0
    fi
fi
trap '[ -n "$keep" ] && kill "$keep" 2>/dev/null; true' EXIT
rc=0
FN_BENCH_MODE=rev33 "$here/fn-cache-test.sh" || rc=$?
exit $rc
