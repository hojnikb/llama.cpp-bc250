#!/usr/bin/env bash
# fn-all.sh - run every board test in a row and pack the results into one archive to upload
#
#   ./fn-all.sh          # everything (~45-60 min)
#   ./fn-all.sh clock    # GPU clock A/B only (~15 min): each model under the GPU governor, then with the clock
#                        # fixed at FN_GPU_FIXED_MHZ (2000) through cyan-skillfish-governor's D-Bus interface
#                        # (dbus.enabled = true in its config.toml); the clock goes back to the governor afterwards
#
# Finds the models under ~/.cache/huggingface, ~/models and ~/Models; set any of these to choose:
#   INKLING=/path/Inkling-2-Mini-....gguf      -> fn-profile.sh (speed, KL divergence, layer dumps, dispatches)
#   FLASHNEXT=/path/...-00001-of-0000N.gguf    -> fn-bench.sh flashnext (balanced, long prompt, fast, quality)
#   DENSE=/path/Qwen3.8-27B-....gguf           -> fn-bench.sh dense-quick (defaults; "dense" mode sweeps ub/fa/KV)
# A model that is not found is skipped. Set SKIP="inkling flashnext dense" (any of them) to leave steps out.
# The expert cache tests (cache-aware routing, cache size, KL divergence of the presets): ./fn-cache-test.sh
# Takes about 45-60 minutes. Close the browser and other big programs first: the GPU uses the same 16 GB.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
. "$here/fn-common.sh"
fn_protect

stamp=$(date +%Y%m%d-%H%M%S)
log="$here/fn-all-$stamp.log"
marker=$(mktemp)
say() { echo "$@" | tee -a "$log"; }

INKLING=${INKLING:-$(fn_find_model '*inkling*2*mini*.gguf')}
FLASHNEXT=${FLASHNEXT:-$(fn_find_model '*flash-next*.gguf')}
DENSE=${DENSE:-$(fn_find_model '*qwen3.8-27b*.gguf')}
SKIP=${SKIP:-}

say "fn-all $stamp on $(uname -n), $(uname -r)"
say "  inkling:   ${INKLING:-not found}"
say "  flashnext: ${FLASHNEXT:-not found}"
say "  dense:     ${DENSE:-not found}"
avail=$(fn_mem_avail_mib)
say "  memory available now: $avail MiB"
if [ "$avail" -lt 13000 ]; then
    say "  WARNING: less than 13 GB free. Close the browser and other big programs (or run from a text console,"
    say "           Ctrl+Alt+F3): the models below take 12-13 GB of the shared memory."
fi
say "  free during the runs is logged in fn-all-$stamp.mem; the watchdog kills a llama process below ${FN_MIN_FREE_MIB:-700} MiB"
fn_watchdog "$here" "$here/fn-all-$stamp.watchdog"
( while sleep 5; do echo "$(date +%T) $(fn_mem_avail_mib)"; done ) > "$here/fn-all-$stamp.mem" &
memlog=$!
trap 'kill $memlog 2>/dev/null' EXIT

step() { # name, command...
    local name=$1; shift
    case " $SKIP " in *" $name "*) say "== $name: skipped (SKIP)"; return ;; esac
    say "== $name: $(date +%T), $(fn_wait_mem) MiB available"
    local t0=$SECONDS rc
    "$@" 2>&1 | tee -a "$log"
    rc=${PIPESTATUS[0]}
    say "== $name: done in $(( (SECONDS - t0) / 60 )) min, exit $rc"
    if [ -s "$here/fn-all-$stamp.watchdog" ]; then
        say "== $name: watchdog kills so far:"; cat "$here/fn-all-$stamp.watchdog" | tee -a "$log"
    fi
    local since="-$(( SECONDS - t0 + 5 ))s"
    if journalctl -k --since "$since" 2>/dev/null | grep -qi "out of memory"; then
        say "== $name: the kernel killed something for memory during this step:"
        journalctl -k --since "$since" 2>/dev/null | grep -i "out of memory" | tee -a "$log"
    fi
}

if [ "${1:-}" = clock ]; then
    [ -n "$INKLING" ]   && step inkling   ./fn-bench.sh clock-dense "$INKLING"
    [ -n "$FLASHNEXT" ] && step flashnext ./fn-bench.sh clock "$FLASHNEXT"
    [ -n "$DENSE" ]     && step dense     ./fn-bench.sh clock-dense "$DENSE"
else
    [ -n "$INKLING" ]   && step inkling   ./fn-profile.sh "$INKLING"
    [ -n "$FLASHNEXT" ] && step flashnext ./fn-bench.sh flashnext "$FLASHNEXT"
    [ -n "$DENSE" ]     && step dense     ./fn-bench.sh dense-quick "$DENSE"
fi

kill $memlog 2>/dev/null
# everything the steps wrote, minus the big raw perf log
files=$(find . -maxdepth 2 -newer "$marker" -type f \( -name 'fn-profile-*' -o -name 'fn-bench-*' -o -name "fn-all-$stamp.*" -o -path '*.dump/*' \) \
    ! -name '*.perf.raw' ! -name '*.bin' ! -name '*.tar.gz' | sort)
rm -f "$marker"
tar czf "fn-all-$stamp.tar.gz" $files
say "results: $here/fn-all-$stamp.tar.gz (upload this one file)"
