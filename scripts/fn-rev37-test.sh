#!/usr/bin/env bash
# fn-rev37-test.sh - rev 37 on the board: everything so far, on llama.cpp b13447
#
#   ./fn-rev37-test.sh                          # all parts, ~3 h
#   FN_PARTS="fn kl" ./fn-rev37-test.sh         # only some parts: ink fn long kl nc
#
# fn-bench.sh rev37, through fn-cache-test.sh:
#   ink   Inkling-2-Mini as Studio starts it (-c 32768 and 131072, --ctx-checkpoints 9): regular mode, context, KV type
#   fn    Flash-Next: balanced, fast, quality, quality-exact; warm start; GPU replay; the copy on a USB drive
#         (<drive>/models, or FN_MIRROR=DIR); the MTP head if one is found (FN_MTP=FILE)
#   long  Studio's quality launch on a ~9,600-token prompt with and without the vision projector (FN_MMPROJ=FILE);
#         quality-exact with token-major and layer-major prompts, whose replies must be identical
#   kl    Flash-Next KL divergence of the presets; layer-major against token-major prompts (rev 36: 0.126 with the
#         copy skipping, 0 without; rev 37 fixes the skipping, so both must be ~0)
#   nc    NemoChonk-Nano-95B-A7B (AtomicChat's MXFP4_MOE GGUF; FN_NEMOCHONK=/path/...-00001-of-00002.gguf): three
#         questions with known answers, the presets, the nc3 behaviour (FLASHNEXT_NC_EXACT=1), long prompts with and
#         without layer-major, the USB copy (both shards under <drive>/models), KL of the presets and of layer-major
# The first request after each start compiles the Vulkan shaders it needs: the warm run absorbs it.
# Close the browser and other big programs first.
#
# NemoChonk download (53.4 GB, optional):
#   hf download AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF --include 'NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE/*' \
#       --local-dir ~/models/AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
. "$here/fn-common.sh"
model=${FLASHNEXT:-$(fn_find_model '*Flash-Next*.gguf')}
[ -n "$model" ] || { echo "Flash-Next not found; FLASHNEXT=/path/...-00001-of-0000N.gguf"; exit 1; }
export FLASHNEXT=$model
export INKLING=${INKLING:-$(fn_find_model '*inkling*2*mini*.gguf')}
nc=${FN_NEMOCHONK:-$(fn_find_model '*NemoChonk*Nano*-00001-of-*.gguf')}
[ -n "$nc" ] || nc=$(fn_find_model '*NemoChonk*Nano*.gguf')
export FN_NEMOCHONK=$nc
cd "$here"
echo "== Flash-Next: $model"
echo "== Inkling: ${INKLING:-not found}"
echo "== NemoChonk: ${FN_NEMOCHONK:-not found (see the top of this script for the download)}"
echo "== parts: ${FN_PARTS:-ink fn long kl nc}"
echo "== CPU governor: $(fn_cpu_gov_info)"
export FN_CPU_GOV=0 # no governor rows in this test
rc=0
FN_BENCH_MODE=rev37 "$here/fn-cache-test.sh" || rc=$?
exit $rc
