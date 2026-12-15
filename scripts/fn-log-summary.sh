#!/usr/bin/env bash
# fn-log-summary.sh - what a llama-server run did, from its log: settings, memory, per-request speed, decode breakdown
#
#   ./fn-log-summary.sh                 # the newest Unsloth Studio llama-server log
#   ./fn-log-summary.sh LOG             # any llama-server log (fn-bench row logs too)
#
# Unsloth Studio writes llama-server's output to ~/.unsloth/studio/logs/llama-server/llama-<time>-port-<port>.log
# (UNSLOTH_STUDIO_HOME or UNSLOTH_HOME move it). Run this while the model is loaded or after unloading it; the
# expert cache prints its totals when the model is unloaded, and its decode breakdown every ~40 tokens meanwhile.
# The lines it checks against are what the rev 30 board run measured (balanced 89-93 ms per token, quality 117-120).
set -uo pipefail

log=${1:-}
if [ -z "$log" ]; then
    for d in "${UNSLOTH_STUDIO_HOME:-}" "${STUDIO_HOME:-}" "${UNSLOTH_HOME:+$UNSLOTH_HOME/studio}" "$HOME/.unsloth/studio"; do
        [ -n "$d" ] && [ -d "$d/logs/llama-server" ] || continue
        log=$(ls -t "$d"/logs/llama-server/llama-*.log 2>/dev/null | head -n 1)
        [ -n "$log" ] && break
    done
fi
[ -n "$log" ] && [ -f "$log" ] || { echo "no log found; give its path: ./fn-log-summary.sh LOG"; exit 1; }
echo "log: $log ($(date -r "$log" '+%Y-%m-%d %H:%M'))"

g() { grep -h "$@" "$log" 2>/dev/null || true; }
strip() { sed -E 's/^[0-9.]+ [A-Z] //; s/^(llama_moe_cache|llama_context|impl|slot +[a-z_]+): *//'; }

echo
echo "== settings"
g -m1 "flashnext: NVMe mode for" | strip | cut -c1-200
g -m1 "flashnext: preset" | strip | fold -s -w 118 | sed 's/^/  /'
g -m1 "flashnext: read-ahead predictor\|moe-predictor auto: no" | strip
g "flashnext predictor:" | strip | head -n 2
g -m1 "llama_context: n_ctx  " | strip
slots=$(g -m1 "llama_context: n_seq_max" | grep -oE '[0-9]+$')
echo "parallel slots: ${slots:-?}"
g -m1 "llama_kv_cache: size =" | strip | cut -c1-160
g -m1 "flash_attn  " | strip
g -m1 "MoE cache size" | strip
g "flashnext mirror: .*also read from\|mirror: auto:" | strip | head -n 3
g -m1 "flashnext GPU boost: [0-9]* MHz while" | strip | cut -c1-120

echo
echo "== requests (prompt tok/s | decode tok/s, decode tokens)"
g "print_timing" | awk '
    /prompt eval time/ { match($0, /\/ *[0-9]+ tokens/); pn = substr($0, RSTART + 1, RLENGTH - 8) + 0
                         match($0, /[0-9.]+ tokens per second/); pp = substr($0, RSTART, RLENGTH - 18) + 0; next }
    /eval time/        { match($0, /\/ *[0-9]+ tokens/); tn = substr($0, RSTART + 1, RLENGTH - 8) + 0
                         match($0, /[0-9.]+ tokens per second/); tg = substr($0, RSTART, RLENGTH - 18) + 0
                         n++; printf "  %3d: prompt %5d tokens at %6.1f tok/s | decode %5d tokens at %5.2f tok/s\n", n, pn, pp, tn, tg }
    END { if (n == 0) print "  (no finished request in the log yet)" }'

echo
echo "== expert cache (decode)"
g "flashnext decode per token" | strip | head -n 1 | sed 's/^/  first: /'
g "flashnext decode per token" | strip | tail -n 1 | sed 's/^/  now:   /'
g "hit rate" | strip | tail -n 1 | sed 's/^/  /'
g "flashnext I/O: [0-9.]* MiB gathered" | strip | tail -n 1 | sed 's/^/  /'
g "flashnext route: [0-9]" | strip | tail -n 1 | fold -s -w 118 | sed 's/^/  /'
g "flashnext mirror: [0-9.]* MiB" | strip | tail -n 1 | sed 's/^/  /'
g "flashnext elastic cache: [0-9]* shrinks" | strip | tail -n 1 | sed 's/^/  /'
g "flashnext prefetch: [0-9]* predicted" | strip | tail -n 1 | cut -c1-160 | sed 's/^/  /'
g "GPU replay: [0-9]* graphs" | strip | tail -n 1 | fold -s -w 118 | sed 's/^/  /'
g "flashnext: CPU boost" | strip | tail -n 1 | sed 's/^/  /'
g "warm start: [0-9]" | strip | tail -n 1 | fold -s -w 118 | sed 's/^/  /'
g "flashnext layer-major: [0-9]" | strip | tail -n 2 | fold -s -w 118 | sed 's/^/  /'
g "draft acceptance" | strip | tail -n 1 | sed 's/^/  /'

echo
echo "== checks"
warn=0
w() { echo "  ! $*"; warn=1; }
pl=$(g -m1 "flashnext: preset")
[ -n "$pl" ] || w "no 'flashnext: preset' line: not NVMe mode, or not this build (check the Studio llama.cpp folder)"
case "$pl" in
    *"substitution routing off"*) case "$pl" in *"preset quality-exact"*|*"preset fast"*) ;; *) w "substitution routing is off: --moe-route-bias 0 was given?" ;; esac ;;
esac
kv=$(g -m1 "llama_kv_cache: size =")
case "$kv" in *"K (q8_0)"*|"") ;; *) w "the KV cache is not q8_0 ($(echo "$kv" | grep -oE 'K \([a-z0-9_]+\)')): a KV cache type set in Studio (or -ctk/-ctv) turns the q8_0 default off; leave it unset or pick q8_0" ;; esac
[ -n "${slots:-}" ] && [ "$slots" -gt 1 ] 2>/dev/null && w "$slots parallel slots: with more than one request at a time, ubatches carry several tokens and substitution routing (single tokens only) and read-ahead stop"
mib=$(g -m1 "MoE cache size" | grep -oE '= *[0-9.]+' | tr -dc '0-9.')
[ -n "$mib" ] && awk -v m="$mib" 'BEGIN { exit !(m < 5600) }' && w "expert cache ${mib%.*} MiB (the board runs had 5,900-6,700): less memory was free at load; close the browser tab(s) and other programs before loading"
el=$(g "flashnext elastic cache: [0-9]* shrinks" | tail -n 1)
sh=$(echo "$el" | grep -oE '^.*elastic cache: [0-9]+' | grep -oE '[0-9]+$')
[ -n "${sh:-}" ] && [ "$sh" -gt 0 ] && w "the cache gave memory back $sh times (memory ran low while running): $(echo "$el" | grep -oE 'smallest [0-9]+ MiB')"
first=$(g "flashnext decode per token" | head -n 1 | grep -oE 'token: [0-9.]+' | tr -dc '0-9.')
now=$(g "flashnext decode per token" | tail -n 1 | grep -oE 'token: [0-9.]+' | tr -dc '0-9.')
if [ -n "$now" ]; then
    awk -v f="$first" -v n="$now" 'BEGIN { exit !(f > 1.3 * n) }' && echo "  - decode got faster as the cache warmed ($first -> $now ms per token): the first replies after loading are slower; the board numbers are measured after a warm-up reply"
fi
[ "$warn" = 0 ] && echo "  nothing unusual found"
