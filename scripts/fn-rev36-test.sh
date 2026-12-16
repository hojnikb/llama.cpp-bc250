#!/usr/bin/env bash
# fn-rev36-test.sh - rev 36 on the board: the field-log fixes, Inkling-2 within host memory, layer-major KV views
#
#   ./fn-rev36-test.sh          # ~50 min
#
# fn-bench.sh rev36, through fn-cache-test.sh:
#   - Inkling-2-Mini as Studio starts it at -c 32768, 65536 and 131072 (--ctx-checkpoints 9): mode, context, KV type
#   - Flash-Next quality as Studio starts it (-c 65536, q8_0 KV, --ctx-checkpoints 9, the vision projector if found;
#     FN_MMPROJ=FILE) on a ~9,600-token prompt: batch 2048 again, checkpoints 2, the projector counted. Also with
#     --moe-vision off and with layer-major prompts; balanced as a reference
#   - layer-major against token-major (KL ~0 expected; rev 35 measured 0.126), also without the copy skipping
# The first request after each start compiles the Vulkan shaders it needs (new in b13358): the warm run absorbs it.
# Close the browser and other big programs first.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
. "$here/fn-common.sh"
model=${FLASHNEXT:-$(fn_find_model '*Flash-Next*.gguf')}
[ -n "$model" ] || { echo "Flash-Next not found; FLASHNEXT=/path/...-00001-of-0000N.gguf"; exit 1; }
export FLASHNEXT=$model
export INKLING=${INKLING:-$(fn_find_model '*inkling*2*mini*.gguf')}
cd "$here"
echo "== model: $model"
echo "== Inkling: ${INKLING:-not found}"
echo "== CPU governor: $(fn_cpu_gov_info)"
export FN_CPU_GOV=0 # no governor rows in this test
rc=0
FN_BENCH_MODE=rev36 "$here/fn-cache-test.sh" || rc=$?
exit $rc
