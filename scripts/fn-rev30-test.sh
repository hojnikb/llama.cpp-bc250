#!/usr/bin/env bash
# fn-rev30-test.sh - the rev 30 defaults
#
#   ./fn-rev30-test.sh                     # ~90 min
#
# fn-bench.sh rev30, through fn-cache-test.sh (governor in charge, do not pin):
#    - balanced and quality as they now are (substitution routing B = 1, q8_0 KV), B = 0.5, without routing, F16 KV
#    - quality-exact (the new preset without routing)
#    - quality with 2 experts read ahead
#    - balanced and quality with the mirror, if the copy is on a USB drive (<drive>/models)
#    - a ~5000-token prompt with and without --nvme-ubatch 4096
#    - the KL divergence of the variants
# Close the browser and other big programs first.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
. "$here/fn-common.sh"
model=${FLASHNEXT:-$(fn_find_model '*Flash-Next*.gguf')}
[ -n "$model" ] || { echo "Flash-Next not found; FLASHNEXT=/path/...-00001-of-0000N.gguf"; exit 1; }
export FLASHNEXT=$model
cd "$here"
FN_BENCH_MODE=rev30 exec "$here/fn-cache-test.sh"
