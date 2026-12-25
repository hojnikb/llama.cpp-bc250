#!/usr/bin/env bash
# fn-sacb-test.sh - Omko's IQ3_XXS against ISTA-DASLab's IQ3_S as coding agents, overnight (SACB, 60 tasks for each file)
#
#   FN_SACB_TASKS=2 ./fn-sacb-test.sh   # a short trial first: downloads, sandbox, two tasks for each file
#   ./fn-sacb-test.sh                   # all of it; the two trial tasks count
#   FN_SACB_HOURS=8 ./fn-sacb-test.sh   # start nothing new after 8 hours
#   ./fn-sacb-test.sh report            # only show the comparison so far
#
# Each task is a bug report for a small Python or TypeScript repository. The model reads, searches and edits files through
# tool calls and never sees the tests that grade it. The files take turns every 4 tasks. Every finished task is kept: after
# Ctrl+C, a crash or a reboot the same command goes on where it stopped (the task in progress starts again).
#
# Needs bubblewrap (the model's code runs without network and without your home folder), and node + npm for the TypeScript
# tasks: sudo pacman -S bubblewrap nodejs npm. The first run downloads the dataset (0.5 MB) and the linters into ~/.cache/fn-sacb,
# and another Node.js (190 MB) as well if the installed one cannot run TypeScript tests in the sandbox.
#
# FN_OMKO=FILE, FN_ISTA=FILE (any two GGUFs work, FN_NAME_A / FN_NAME_B name them), FN_SACB_LANG=python|typescript,
# FN_SACB_DIR (results, default fn-sacb-results), FN_SACB_EFFORT=low|high (default: the model's own),
# FN_SACB_ARGS (server options, default "--nvme-mode on --moe-preset quality").
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
. "$here/fn-common.sh"
dir=${FN_SACB_DIR:-$here/fn-sacb-results}
names=(--name-a "${FN_NAME_A:-Omko IQ3_XXS}" --name-b "${FN_NAME_B:-ISTA IQ3_S}")
if [ "${1:-}" = report ]; then exec python3 "$here/fn-sacb.py" report --dir "$dir" "${names[@]}"; fi
[ $# = 0 ] || { echo "unknown argument: $1 (only 'report'; the rest is set with FN_... variables, see the top of this script)"; exit 2; }
om=${FN_OMKO:-$(fn_find_model '*NemoChonk*Nano*OM-IQ3_XXS*.gguf')}
[ -n "$om" ] && [ -f "$om" ] || { echo "Omko's IQ3_XXS not found${om:+: $om}; FN_OMKO=/path/to/the.gguf"; exit 1; }
is=${FN_ISTA:-$(fn_find_model 'NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf')}
[ -n "$is" ] || is=$(fn_find_model 'ista-iq3s.gguf')
[ -n "$is" ] && [ -f "$is" ] || { echo "ISTA's IQ3_S not found${is:+: $is}; FN_ISTA=/path/to/the.gguf"; exit 1; }
[ "$(readlink -f "$om")" != "$(readlink -f "$is")" ] || { echo "FN_OMKO and FN_ISTA are the same file: $om"; exit 1; }
# the machine must not go to sleep in the middle of the night
if [ -z "${FN_INHIBIT:-}" ] && command -v systemd-inhibit > /dev/null && systemd-inhibit --what=idle:sleep true 2> /dev/null; then
    export FN_INHIBIT=1
    exec systemd-inhibit --what=idle:sleep --who=fn-sacb-test --why="SACB test" "$here/fn-sacb-test.sh"
fi
usb_copy() { # FILE: 0 if a USB drive has a copy with the same name and size in models/
    local tgt src d n s; n=$(basename "$1"); s=$(stat -L -c %s "$1")
    while read -r tgt src; do
        case "$src" in /dev/*) ;; *) continue ;; esac
        tgt=$(printf '%b' "$tgt")
        readlink -f "/sys/class/block/$(basename "$src")" 2>/dev/null | grep -q /usb || continue
        for d in "$tgt/models" "$tgt"/models/*/ "$tgt"; do
            [ -f "${d%/}/$n" ] && [ "$(stat -c %s "${d%/}/$n")" = "$s" ] && return 0
        done
    done < <(findmnt -rn -o TARGET,SOURCE 2>/dev/null)
    return 1
}
mkdir -p "$dir"
stamp=$(date +%Y%m%d-%H%M%S)
log="$dir/run-$stamp.log"
say() { echo "$@" | tee -a "$log"; }
say "fn-sacb-test $stamp on $(uname -n), $(uname -r), $(fn_mem_avail_mib) MiB available"
say "== A: $om"
say "== B: $is"
if usb_copy "$om" && usb_copy "$is"; then
    export LLAMA_ARG_MOE_MIRROR=auto; say "== both files are read from the USB copy too"
else
    export LLAMA_ARG_MOE_MIRROR=off; say "== not both files have a USB copy: the M.2 drive only, for both"
fi
# the linter and the tests run next to the server: 384 MiB more stay free than usual, or the watchdog would kill the server
export FLASHNEXT_HOST_RESERVE_MIB=${FLASHNEXT_HOST_RESERVE_MIB:-384}
export FLASHNEXT_ELASTIC_LOW_MIB=${FLASHNEXT_ELASTIC_LOW_MIB:-1152}
fn_protect
fn_watchdog "$here" "$dir/watchdog.log"
args=(--dir "$dir" --model-a "$om" --model-b "$is" "${names[@]}" --lang "${FN_SACB_LANG:-all}" --tasks "${FN_SACB_TASKS:-0}" --hours "${FN_SACB_HOURS:-0}")
[ -n "${FN_SACB_DATA:-}" ] && args+=(--data "$FN_SACB_DATA")
[ -n "${FN_SACB_EFFORT:-}" ] && args+=(--effort "$FN_SACB_EFFORT")
[ -n "${FN_SACB_ARGS:-}" ] && args+=("--server-args=$FN_SACB_ARGS")
trap : INT # Ctrl+C goes to the test, which stops the server and shows the comparison; then this script packs the results
rc=0
python3 -u "$here/fn-sacb.py" run "${args[@]}" 2>&1 | tee -a -i "$log" || rc=$?
if [ -s "$dir/watchdog.log" ]; then say "== watchdog kills so far:"; tail -n 5 "$dir/watchdog.log" | tee -a "$log"; fi
if [ -s "$dir/results.jsonl" ] || [ -s "$dir/check-output.txt" ]; then
    tar czf "$here/fn-sacb-$stamp.tar.gz" -C "$(dirname "$dir")" --exclude='*.hot' --exclude='*.html' --exclude=work "$(basename "$dir")"
    say "results: $here/fn-sacb-$stamp.tar.gz (upload this one file)"
fi
exit $rc
