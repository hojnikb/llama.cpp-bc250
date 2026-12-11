#!/usr/bin/env bash
# fn-profile.sh - Inkling-2 decode speed and output checks on the BC-250
#
#   ./fn-profile.sh /path/to/Inkling-2-Mini-....gguf
#
# Graph changes for Inkling (each can be turned off for A/B):
#   LLAMA_ARG_SITU_FUSED=0  SITU activation as separate ops (rev 4)
#   LLAMA_ARG_CONV_FUSED=0  short convolutions with taps, residual and scale as separate ops (rev 6)
#   LLAMA_ARG_GATE_FUSED=0  loop-controller tail as separate ops (rev 7)
#   LLAMA_ARG_MIX_DIRECT=0  depth mixes through the f16-staged matmul (rev 6; decode only since rev 7)
#   LLAMA_ARG_CONV_SPLIT=0  decode convolutions with the concat and the state copy as separate ops (rev 9)
#   LLAMA_ARG_CTRL_FUSED=0  decode loop controllers as 6 ops instead of 2 (rev 9)
#   LLAMA_ARG_CLIP_FUSED=0  Q/K/R clip as separate mul, l2_norm, scale, mul ops (rev 12)
#   LLAMA_ARG_MIX_FUSED=0   decode depth mixes as 6 ops (rms_norm, concat, 2 mul_mat, soft_max, copy) instead of 2
#                           (rev 15: 2 ops +8%; rev 14's 1-op version was 7% slower)
#   GGML_VK_NARROW_BARRIERS=1  compute-only barriers (rev 9: no measurable difference, so off by default)
#   GGML_VK_MAX_NODES_PER_SUBMIT=100  upstream's submit size (rev 8 uses 1000 on gfx1013)
# 1. speed: rev 16 default (two-op depth mix, +8% in rev 15) vs mix off (earlier: clip +3.8%, controllers +2.6%, conv split +4.4%)
# 2. KL divergence against the unfused graph (ub 1), with the rounding control: upstream's own Vulkan fusions off
# 3. (FN_PROFILE_DUMPS=1 only) layer by layer: where fused and unfused first differ, on the GPU and on the CPU
# 4. GPU time, dispatches and barriers per decode token, and how much of each token the CPU is busy
# Results go to fn-profile-<date>.txt next to this script.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
model=${1:?model path}
out="$here/fn-profile-$(date +%Y%m%d-%H%M%S).txt"
bench="$here/llama-bench"
common=(-m "$model" -ngl 999 -fa 1 -ub 512 -r 3 -o md)
err="$out.stderr"
. "$here/fn-common.sh"
fn_protect
fn_watchdog "$here" "$out.watchdog"

log() { echo "$@" | tee -a "$out"; }
# run llama-bench with the given env, print its rows with a label; on no rows, show why
bench_row() {
    local label=$1; shift
    local envs=()
    while [ $# -gt 0 ] && [[ $1 == *=* ]]; do envs+=("$1"); shift; done
    local rows
    fn_wait_mem > /dev/null
    rows=$(env "${envs[@]}" "$bench" "${common[@]}" "$@" 2>"$err" | grep -E "^\| (inkling|[a-z])" | grep -v "^| model")
    if [ -n "$rows" ]; then
        echo "$rows" | sed "s/^/$label /" | tee -a "$out"
    else
        log "$label FAILED: $(tail -n 3 "$err" | tr '\n' ' ')"
    fi
}

ALL_OFF=(LLAMA_ARG_SITU_FUSED=0 LLAMA_ARG_CONV_FUSED=0 LLAMA_ARG_GATE_FUSED=0 LLAMA_ARG_MIX_DIRECT=0 LLAMA_ARG_CLIP_FUSED=0 LLAMA_ARG_REL_BIAS_MV=0)
# rev 19 default = the rev 17 graph; the norm-after-mix fusion (rev 19 shader) is opt-in
MIXNORM=(LLAMA_ARG_MIX_NORM_FUSED=1)
REV5=(LLAMA_ARG_CONV_FUSED=0 LLAMA_ARG_GATE_FUSED=0 LLAMA_ARG_MIX_DIRECT=0 GGML_VK_MAX_NODES_PER_SUBMIT=100)

log "== 1) rev 19 default (= rev 17 graph) vs the norm-after-mix fusion with rev 19's shader, twice"
log "   (rev 18: both of its changes on 58.9, rev 17 graph 61.2, rel-bias mat-vec alone 57.6, norm fusion alone 61.0)"
fn_gpu_sample "$out.gpu" > /dev/null 2>&1 &
gpu_pid=$!
for pass in 1 2; do
    bench_row "rev19         " X=1                      -p 512 -n 128
    bench_row "mix-norm      " "${MIXNORM[@]}"          -p 512 -n 128
done
log "-- at depth 4096"
bench_row "rev19         " X=1                      -p 0 -n 128 -d 4096
bench_row "mix-norm      " "${MIXNORM[@]}"          -p 0 -n 128 -d 4096
kill $gpu_pid 2>/dev/null || true; wait $gpu_pid 2>/dev/null || true
log "   $(fn_gpu_summary "$out.gpu") (section 1, prompt and decode)"

log "== 2) KL divergence vs the fully unfused graph, decoding one token at a time (-ub 1)"
log "   control: the unfused graph with upstream's own Vulkan fusions off (rms_norm+mul, multi-add, top-k MoE, ...),"
log "   i.e. how much this model moves from rounding changes alone"
text="$out.text"
# rev 23: a fixed text (rev 22's README), so the numbers compare across revs (the README and patch change every rev)
cat "$here/fn-kld-text.txt" > "$text"
base="$here/fn-profile-kld.bin"
ppl=("$here/llama-perplexity" -m "$model" -ngl 999 -f "$text" -c 512 --chunks 3 -ub 1)
fn_wait_mem > /dev/null
env "${ALL_OFF[@]}" "${ppl[@]}" --kl-divergence-base "$base" 2>&1 | grep -E "Final estimate" | sed "s/^/  unfused: /" | tee -a "$out"
kld() {
    local label=$1; shift
    fn_wait_mem > /dev/null
    env "$@" "${ppl[@]}" --kl-divergence-base "$base" --kl-divergence 2>&1 |
        grep -E "^Mean PPL\(Q\)/|^Mean    KLD|^Maximum KLD|^Same top p" | sed "s/^/  $label: /" | tee -a "$out"
}
kld "rev19 (defaults)         " X=1
kld "rev19, mix-norm          " "${MIXNORM[@]}"
kld "unfused again            " "${ALL_OFF[@]}"
rm -f "$base"

if [ "${FN_PROFILE_DUMPS:-0}" = 1 ]; then
log "== 3) layer by layer, first 24 tokens of the README, one token at a time"
log "   rel = relative L2 difference to the unfused run; 'expert picks changed' counts routed experts that differ"
dumpdir="$out.dump"; mkdir -p "$dumpdir"
prompt=$(head -c 2000 "$here/README.md")
dump() { # name, ngl, env...
    local name=$1 ngl=$2; shift 2
    fn_wait_mem > /dev/null
    local extra=()
    [ "$ngl" = 0 ] && extra=(-dev none --no-host --no-repack)
    env "$@" "$here/llama-fn-dump" -m "$model" -ngl "$ngl" "${extra[@]}" -fa 1 -c 256 -p "$prompt" --fn-dump-tokens 24 \
        -o "$dumpdir/$name.bin" > "$dumpdir/$name.log" 2>&1 || log "  dump $name FAILED: $(tail -n 2 "$dumpdir/$name.log" | tr '\n' ' ')"
}
cmp_dump() { python3 "$here/fn-dump-compare.py" "$dumpdir/$1.bin" "$dumpdir/$2.bin" "$3" -v > "$dumpdir/$3.txt" 2>&1; grep "^summary" "$dumpdir/$3.txt" | tee -a "$out"; }
dump gpu-unfused   999 "${ALL_OFF[@]}"
dump gpu-unfused2  999 "${ALL_OFF[@]}"
dump gpu-situ      999 LLAMA_ARG_CONV_FUSED=0 LLAMA_ARG_GATE_FUSED=0 LLAMA_ARG_MIX_DIRECT=0
dump gpu-conv      999 LLAMA_ARG_SITU_FUSED=0 LLAMA_ARG_GATE_FUSED=0 LLAMA_ARG_MIX_DIRECT=0
dump gpu-nofusion  999 "${ALL_OFF[@]}" GGML_VK_DISABLE_FUSION=1
dump cpu-unfused   0   "${ALL_OFF[@]}"
dump cpu-situ      0   LLAMA_ARG_CONV_FUSED=0 LLAMA_ARG_GATE_FUSED=0 LLAMA_ARG_MIX_DIRECT=0
dump cpu-conv      0   LLAMA_ARG_SITU_FUSED=0 LLAMA_ARG_GATE_FUSED=0 LLAMA_ARG_MIX_DIRECT=0
cmp_dump gpu-unfused gpu-unfused2 gpu-determinism
cmp_dump gpu-unfused gpu-situ     gpu-situ
cmp_dump gpu-unfused gpu-conv     gpu-conv
cmp_dump gpu-unfused gpu-nofusion gpu-control-upstream-fusion-off
cmp_dump cpu-unfused cpu-situ     cpu-situ
cmp_dump cpu-unfused cpu-conv     cpu-conv
cmp_dump cpu-unfused gpu-unfused  cpu-vs-gpu-unfused
rm -f "$dumpdir"/*.bin
log "   per-tensor tables: $dumpdir/*.txt"
fi

log "== 4) GPU time and dispatches per decode token (the perf logger serializes the ops, so its total is an upper bound)"
fn_wait_mem > /dev/null
GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_SHAPES=1 "$bench" -m "$model" -ngl 999 -fa 1 -p 0 -n 8 -r 1 -o md 2> "$out.perf.raw" >/dev/null
awk '/^Vulkan Timings:/{blk=""} {blk=blk $0 "\n"} END{printf "%s", blk}' "$out.perf.raw" > "$out.perf.last"
grep -E " x |Total time" "$out.perf.last" | sort -t= -k2 -rn | head -25 | tee -a "$out"
awk '/ x /{ if (match($0, /: [0-9]+ x /)) n += substr($0, RSTART + 2, RLENGTH - 5) } END{print "dispatches per decode token: " n " (rev 5: 4799, rev 6: 4040, rev 7: 3560, rev 10: 2792, rev 13: 2536, rev 14: 1962, rev 15-17 and 19: 2082; rev 18: 2030)"}' "$out.perf.last" | tee -a "$out"

log "-- barriers per decode token (GGML_VK_SYNC_LOGGER: one 'sync' per barrier, nodes listed per graph)"
for nb in 1; do
    fn_wait_mem > /dev/null
    GGML_VK_NARROW_BARRIERS=$nb GGML_VK_SYNC_LOGGER=1 "$bench" -m "$model" -ngl 999 -fa 1 -p 0 -n 2 -r 1 -o md 2> "$out.sync.raw" >/dev/null
    # the last graph is a decode token: node indices start over for each graph
    awk -v nb=$nb '/^sync/{s++; next} /^[0-9]+ /{ if ($1 + 0 < prev && n > 0) { ls = s; ln = n; s = 0; n = 0 } prev = $1 + 0; n++ }
        END { if (n > 0) { ls = s; ln = n } printf "  %d barriers, %d graph nodes per decode token (rev 13: 1718, 3608; rev 16/17/19: 1451, 3154; rev 18: 1392, 3038)\n", ls, ln }' "$out.sync.raw" | tee -a "$out"
done
rm -f "$out.sync.raw"

log "-- CPU time per decode token: 288 minus 32 generated tokens, so loading and the prompt cancel out"
cpu_run() { # n_gen -> "wall user sys" in seconds
    local TIMEFORMAT='%R %U %S'
    # one CPU thread: with every layer on the GPU the others would only spin and count as CPU time
    { time "$bench" -m "$model" -ngl 999 -fa 1 -t 1 -p 0 -n "$1" -r 1 -o md > /dev/null 2>&1 ; } 2>&1 | tail -n 1
}
fn_wait_mem > /dev/null; read -r w1 u1 s1 <<< "$(cpu_run 32)"
fn_wait_mem > /dev/null; read -r w2 u2 s2 <<< "$(cpu_run 288)"
awk -v w1=$w1 -v u1=$u1 -v s1=$s1 -v w2=$w2 -v u2=$u2 -v s2=$s2 'BEGIN {
    w = (w2 - w1)/256*1000; c = ((u2 + s2) - (u1 + s1))/256*1000
    printf "  per decode token: %.2f ms wall, %.2f ms CPU (user+sys, all threads) = %.0f%% of the wall time\n", w, c, 100*c/w }' | tee -a "$out"
log "  (near 100%: the CPU recording and submitting the ops is the limit; well below: the GPU is)"

log "results: $out"
