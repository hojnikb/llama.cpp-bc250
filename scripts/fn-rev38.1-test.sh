#!/usr/bin/env bash
# fn-rev38.1-test.sh - rev 38.1 on the board (llama.cpp b13539): NemoChonk-Nano speed, then regressions
#
#   ./fn-rev38.1-test.sh                        # all parts, ~2.5 h (NemoChonk alone ~1.7 h)
#   FN_PARTS="nc" ./fn-rev38.1-test.sh          # only some parts: nc fn ink kl
#
# fn-bench.sh rev381, through fn-cache-test.sh:
#   nc    NemoChonk-Nano-95B-A7B (FN_NEMOCHONK=/path/...-00001-of-00002.gguf; the USB copy under <drive>/models is used
#         if there is one): three questions with known answers; balanced and quality with the rev 38.1 changes, each
#         against the rev 38 way (-pfold: the rev 38 read-ahead, -noreuse: no Vulkan command buffer reuse,
#         -studio-oldtopp: the old top-p sort); candidates for new defaults: read-ahead in quality (-ra2, -ra4),
#         read-ahead 4 in balanced, ubatch 1024; Studio's sampling (-studio); a long prompt; KL of presets and candidates
#   fn    Flash-Next presets, its read-ahead against rev 38's, command buffer reuse off, read-ahead in quality
#   ink   Inkling-2-Mini at 32k
#   kl    KL divergence (Flash-Next presets; with nc also NemoChonk's)
# The first request after each start compiles the Vulkan shaders it needs: the warm run absorbs it.
# Close the browser and other big programs first.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
. "$here/fn-common.sh"
model=${FLASHNEXT:-$(fn_find_model '*Flash-Next*.gguf')}
nc=${FN_NEMOCHONK:-$(fn_find_model '*NemoChonk*Nano*-00001-of-*.gguf')}
[ -n "$nc" ] || nc=$(fn_find_model '*NemoChonk*Nano*.gguf')
export FN_NEMOCHONK=$nc
if [ -z "$model" ]; then
    [ -n "$nc" ] || { echo "neither Flash-Next nor NemoChonk found; FLASHNEXT=... or FN_NEMOCHONK=..."; exit 1; }
    echo "== Flash-Next not found (FLASHNEXT=/path/...gguf): NemoChonk and Inkling only"
    model=$nc
    FN_PARTS=$(echo " ${FN_PARTS:-nc ink kl} " | sed 's/ fn / /g; s/^ *//; s/ *$//')
    export FN_PARTS
fi
export FLASHNEXT=$model
export INKLING=${INKLING:-$(fn_find_model '*inkling*2*mini*.gguf')}
cd "$here"
echo "== Flash-Next: $model"
echo "== Inkling: ${INKLING:-not found}"
echo "== NemoChonk: ${FN_NEMOCHONK:-not found (hf download AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF ...)}"
echo "== parts: ${FN_PARTS:-nc fn ink kl}"
echo "== CPU governor: $(fn_cpu_gov_info)"
export FN_CPU_GOV=0 # no governor rows in this test
rc=0
FN_BENCH_MODE=rev381 "$here/fn-cache-test.sh" || rc=$?
exit $rc
