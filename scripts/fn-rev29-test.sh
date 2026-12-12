#!/usr/bin/env bash
# fn-rev29-test.sh - substitution cache-aware routing (rev 29, --moe-route-bias B)
#
#   ./fn-rev29-test.sh
#
# Experimental, off by default. While decoding, the router's top 16 candidates of each MoE layer are scored log(weight)
# + B if the expert is in the GPU expert cache (or read ahead), log(weight) otherwise; the best keep their places, so an
# uncached kept expert is replaced by a cached candidate whose weight is at least e^-B of its own (B = 1: 37%), and the
# substitute gets its own router weight. Fewer experts are read from disk; the output changes a little (KL below).
# The test (~75 min, governor in charge, do not pin), through fn-cache-test.sh:
#  1. balanced, balanced with B = 1 and 2, balanced without the rank-3 drop but with B = 1, quality with and without B = 1
#  2. q8_0 KV cache (frees memory for the expert cache) and a long prompt with --nvme-ubatch 4096
#  3. the MTP draft context alone (--moe-route-bias-mtp 1, exact output), if the GGUF has an MTP head
#  4. KL divergence against the full model for the routing variants (one sequence, one token at a time)
# Close the browser and other big programs first.
here=$(cd "$(dirname "$0")" && pwd)
FN_BENCH_MODE=rev29 exec "$here/fn-cache-test.sh" "$@"
