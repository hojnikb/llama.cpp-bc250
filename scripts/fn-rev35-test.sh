#!/usr/bin/env bash
# fn-rev35-test.sh - rev 35 on the board: Inkling-2-Mini back in regular mode, contexts above 64k, llama.cpp b13358
#
#   ./fn-rev35-test.sh          # ~50 min (+10 min with an MTP head)
#
# fn-bench.sh rev35, through fn-cache-test.sh:
#   - Inkling-2-Mini (found in the HF cache or ~/models; INKLING=FILE) at -c 32768, 65536 (Studio's Auto) and 131072,
#     plus --nvme-mode on (what rev 34's auto mode did with it). The log lines show the mode, context and KV type
#   - Flash-Next balanced at -c 65536 (runs at the preset's 32k) and -c 131072 (rev 35 honors it), quality, quality-exact
#   - MTP drafting with a separate MTP head, if one is found (FN_MTP=FILE), without extra memory kept free
#   - KL divergence: quality-exact and balanced against the full model; layer-major against token-major (~0)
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
FN_BENCH_MODE=rev35 "$here/fn-cache-test.sh" || rc=$?
exit $rc
