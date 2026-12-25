#!/usr/bin/env bash
# fn-cache-test.sh - the Flash-Next expert cache tests (rev 21-23) in one go, results packed into one archive to upload
#
#   ./fn-cache-test.sh
#
# Runs ./fn-bench.sh cache on Qwen3.8 Flash-Next (~45 min):
#  - server rows (requests through the chat endpoint): balanced (keeps 3 experts, the rest only if cached), balanced
#    without cache-aware routing, fast, quality, and quality with cache-aware routing keeping 4 and 5; every row logs
#    decode tok/s, the time per token, the GPU clock, the lowest MemAvailable, and saves the replies (repetition check)
#  - KL divergence against the full model (all 10 experts per token) on fn-kld-text.txt (fixed since rev 23): the
#    presets and variants, and balanced with rev 22's renormalized weights for comparison
#  - the recorded expert routing of balanced and quality replayed through other cache policies (fn-cache-sim.py)
#
# Stops a row whose server does not answer within FN_REQ_TIMEOUT_S (600 s), and the whole run if a server cannot be
# stopped (stuck in the GPU driver); Ctrl+C also still packs what is there. FN_CACHE_EXTRA_MIB="512" adds a row with a
# bigger expert cache (only if the previous row left enough free memory). FN_CACHE_PARTS="kld sim" skips the server
# rows and reuses the cache sizes and routing traces of the newest earlier run in this folder (its files are packed too).
#
# Finds the model under ~/.cache/huggingface, ~/models, ~/Models, ~/llm and ~/Downloads; FLASHNEXT=/path/...-00001-of-0000N.gguf
# to choose. Pin the GPU clock (2000 MHz) as for the last runs so the numbers compare. Close the browser and other big
# programs first: the GPU uses the same 16 GB.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
. "$here/fn-common.sh"
fn_protect

stamp=$(date +%Y%m%d-%H%M%S)
bench_mode=${FN_BENCH_MODE:-cache}
name="fn-$bench_mode-test-$stamp"
log="$here/$name.log"
marker=$(mktemp)
say() { echo "$@" | tee -a "$log"; }

FLASHNEXT=${FLASHNEXT:-$(fn_find_model '*flash-next*.gguf')}
say "fn-$bench_mode-test $stamp on $(uname -n), $(uname -r)"
say "  flashnext: ${FLASHNEXT:-not found}"
if [ -z "$FLASHNEXT" ]; then
    say "  Qwen3.8 Flash-Next not found; set FLASHNEXT=/path/to/the/first/shard.gguf"
    exit 1
fi
# rev 40.1: what holds the memory, and optionally drop the caches first
fn_mem_report "  memory: " | tee -a "$log"
if [ "${FN_DROP_CACHES:-0}" = 1 ]; then
    before=$(fn_mem_avail_mib)
    if fn_drop_caches; then
        sleep 2
        say "  FN_DROP_CACHES=1: caches dropped and memory compacted: MemAvailable $before -> $(fn_mem_avail_mib) MiB"
        fn_mem_report "  memory after: " | tee -a "$log"
    else
        say "  FN_DROP_CACHES=1: needs root (run as root, or allow passwordless sudo for it); caches left as they are"
    fi
fi
avail=$(fn_mem_avail_mib)
say "  memory available now: $avail MiB"
if [ "$avail" -lt 13000 ]; then
    say "  WARNING: less than 13 GB free. Close the browser and other big programs (or run from a text console,"
    say "           Ctrl+Alt+F3): Flash-Next takes 12-13 GB of the shared memory."
fi
d=$(fn_gpu_dir)
if [ -n "$d" ]; then
    say "  GPU clock now: $(sed -n 's/^[0-9]*: *\([0-9]*\)[Mm]hz.*\*.*/\1/p' "$d/pp_dpm_sclk" 2>/dev/null | head -1) MHz ($(case "$bench_mode" in quants|rev2[6-9]*|rev3[0-9]*|rev4[0-9]*) true;; *) false;; esac && echo "leave the governor in charge, do not pin" || echo "pin it for comparable numbers"))"
fi
say "  free during the run is logged in $name.mem; the watchdog kills a llama process below ${FN_MIN_FREE_MIB:-700} MiB"
fn_watchdog "$here" "$here/$name.watchdog"
( while sleep 5; do echo "$(date +%T) $(fn_mem_avail_mib)"; done ) > "$here/$name.mem" &
memlog=$!
# without the server rows, the newest earlier run's files are used and packed
prev_run=
case " ${FN_CACHE_PARTS:-rows kld sim} " in
    *" rows "*) ;;
    *) prev_run=$(ls -t fn-bench-$bench_mode-*.tsv 2>/dev/null | head -n 1)
       say "  reusing the cache sizes and traces of ${prev_run:-no earlier run (none found)}" ;;
esac

packed=
pack() {
    [ -n "$packed" ] && return
    packed=1
    kill $memlog 2>/dev/null
    local files
    files=$( { find . -maxdepth 1 -newer "$marker" -type f \( -name "fn-bench-$bench_mode-*" -o -name "$name.*" \) ! -name '*.bin' ! -name '*.tar.gz'
               [ -n "$prev_run" ] && find . -maxdepth 1 -type f -name "$prev_run*" ! -name '*.bin' ! -name '*.tar.gz'
               for x in ${FN_PACK_EXTRA:-}; do [ -f "$x" ] && echo "./$(basename "$x")"; done; } | sort -u)
    rm -f "$marker"
    tar czf "$name.tar.gz" $files
    say "results: $here/$name.tar.gz (upload this one file)"
}
trap pack EXIT
trap 'say "== interrupted, packing what is there"; exit 130' INT TERM

t0=$SECONDS
say "== $bench_mode: $(date +%T), $(fn_wait_mem) MiB available"
./fn-bench.sh "$bench_mode" "$FLASHNEXT" 2>&1 | tee -a "$log"
rc=${PIPESTATUS[0]}
say "== $bench_mode: done in $(( (SECONDS - t0) / 60 )) min, exit $rc"
fn_mem_report "  memory at the end: " | tee -a "$log"
[ "$rc" = 3 ] && say "== stopped early: a llama-server could not be stopped (see the lines above); reboot before the next run"
if [ -s "$here/$name.watchdog" ]; then
    say "== watchdog kills:"; tee -a "$log" < "$here/$name.watchdog"
fi
since="-$(( SECONDS - t0 + 5 ))s"
if journalctl -k --since "$since" 2>/dev/null | grep -qiE "out of memory|amdgpu.*(timeout|reset|fault)"; then
    say "== kernel messages about memory or the GPU during the run:"
    journalctl -k --since "$since" 2>/dev/null | grep -iE "out of memory|amdgpu.*(timeout|reset|fault)" | tail -n 30 | tee -a "$log"
fi
