#!/usr/bin/env bash
# fn-rev27-test.sh - the rev 27 regression test, packed into one archive to upload
#
#   ./fn-rev27-test.sh
#
# Rev 27 is rebased on a newer llama.cpp (b13190) and changes defaults: --gpu-boost 2000 in NVMe mode, overlap on, the
# elastic cache on (no extra growth). Run it with the GPU governor in charge, as you use it (do not pin).
# Runs ./fn-bench.sh rev27 on Qwen3.8 Flash-Next (~45 min), through fn-cache-test.sh (finds the model, watchdog, packing):
#  - fast, balanced, quality, quality-aware4 with the new defaults; balanced without the boost; a longer prompt;
#    balanced under memory pressure (fn-memhog.py down to 1000 MiB free, the cache gives memory back below 1200 MiB)
#  - KL divergence of balanced (with and without cache-aware routing), fast and quality against the full model:
#    rev 22-25 gave 0.264825 for balanced without cache-aware routing, so the same value means the new base did not
#    change the output
# Close the browser and other big programs first. For Inkling-2-Mini and Qwen3.8-27B run ./fn-all.sh as before.
here=$(cd "$(dirname "$0")" && pwd)
FN_BENCH_MODE=rev27 exec "$here/fn-cache-test.sh" "$@"
