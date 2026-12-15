#!/usr/bin/env bash
# fn-rev34-test.sh - rev 34 on the board: new defaults and the three tandem.cpp experiments
#
#   ./fn-rev34-test.sh          # ~1 h (+20 min with an MTP head)
#   FN_SKIP_SPEED=1 ./fn-rev34-test.sh   # only the MTP rows and the KL checks (~25 min)
#
# fn-bench.sh rev34, through fn-cache-test.sh:
#   - the CPU boost (on by default now) against --moe-cpu-boost off; the rev 33 readbacks (FLASHNEXT_AUX=0 = rev 32)
#   - the GPU replay together with the rev 33 readbacks
#   - warm start: --moe-warm on reads back the hot list the rows before wrote (first reply speed, load time)
#   - layer-major prompts: a ~9600-token prompt token-major and with 1-layer windows (FN_LM2=1 adds 2-layer windows, FN_XLONG=1 ~19k tokens)
#   - MTP drafting with a separate MTP head, if one is found (HF cache, ~/models; FN_MTP=FILE). For Qwen3.8:
#       hf download ewhacc/qwen38-mtp-outq4_K-expsq4_K
#   - KL divergence: quality-exact with the old and new readbacks (identical), and layer-major against token-major
#     prompt processing (~0)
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
FN_BENCH_MODE=rev34 "$here/fn-cache-test.sh" || rc=$?
exit $rc
