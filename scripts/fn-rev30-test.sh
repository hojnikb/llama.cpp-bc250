#!/usr/bin/env bash
# fn-rev30-test.sh - the rev 30 defaults and the fitted read-ahead predictor
#
#   ./fn-rev30-test.sh                     # ~90 min, plus ~25 min the first time (calibration)
#
# 1. If there is no fitted predictor for the model yet (~/.cache/llama.cpp-bc250/<model>.fnpred) and numpy is
#    installed, fn-pred-calibrate.sh makes one first (FN_PRED_CALIBRATE=0 skips it; sudo pacman -S python-numpy)
# 2. fn-bench.sh rev30, through fn-cache-test.sh (governor in charge, do not pin):
#    - balanced and quality as they now are (substitution routing B = 1, q8_0 KV), B = 0.5, without routing, F16 KV
#    - quality-exact (the new preset without routing)
#    - the fitted predictor against the next layer's router (balanced; quality with 2 experts read ahead)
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
base=$(basename "$model" | sed -E 's/(-[0-9]{5}-of-[0-9]{5})?\.gguf$//')
pred=${XDG_CACHE_HOME:-$HOME/.cache}/llama.cpp-bc250/$base.fnpred
if [ ! -f "$pred" ] && [ "${FN_PRED_CALIBRATE:-1}" != 0 ]; then
    if python3 -c 'import numpy' 2>/dev/null; then
        echo "== no fitted predictor for $base yet: fn-pred-calibrate.sh runs first (~25 min), then the bench (~90 min)"
        "$here/fn-pred-calibrate.sh" "$model" || echo "== calibration failed, the bench runs without predictor rows"
    else
        echo "== no fitted predictor and no numpy (sudo pacman -S python-numpy): the bench runs without predictor rows"
    fi
fi
cal=$(ls -t fn-pred-calibrate-*.log 2>/dev/null | head -n 1 || true)
export FN_PACK_EXTRA="${cal:+$cal $cal.server}"
FN_BENCH_MODE=rev30 exec "$here/fn-cache-test.sh"
