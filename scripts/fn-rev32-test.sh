#!/usr/bin/env bash
# fn-rev32-test.sh - every rev 32 change on the board
#
#   ./fn-rev32-test.sh          # ~2.5 h (~3 h with a copy of the model on a USB drive)
#
# fn-bench.sh rev32, through fn-cache-test.sh (governor in charge, do not pin):
#   - quality and quality-exact with prompt batch 2048 (was 1024), and a ~5000-token prompt at 2048 against 1024
#   - substitution routing with a cap on the displaced router weight (--moe-route-cap 0.10, 0.06) and with the top 2
#     experts protected (--moe-route-protect 2), speed and KL divergence
#   - the GPU replay experiment (--moe-gpu-replay on) for balanced, quality and quality-exact; its replies and KL
#     divergence must equal those without it (quality-exact: exactly)
#   - quality-exact with the copy on a USB drive (<drive>/models), with and without the replay
#   - the CPU governor "performance" against the default (asks for your sudo password once, at the start;
#     FN_CPU_GOV=0 skips these rows)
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
FN_BENCH_MODE=rev32 "$here/fn-cache-test.sh" || rc=$?
exit $rc
