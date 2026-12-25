#!/usr/bin/env bash
# fn-bench.sh - measure the flashnext build on the board, so only measured wins become defaults.
#
#   ./fn-bench.sh flashnext MODEL.gguf     # Flash-Next in NVMe mode: presets x I/O paths, decode/prefill tok/s
#   FN_OMKO=A.gguf FN_ISTA=B.gguf ./fn-bench.sh quants A.gguf  # two quants of NemoChonk-Nano: speed, tasks, KLD (~1 h 15 min; fn-quant-test.sh)
#   ./fn-bench.sh rev415 MODEL.gguf        # rev 41.5: the warm start as the default, the memory with MTP drafts (~15 min)
#   ./fn-bench.sh rev414 MODEL.gguf        # rev 41.4: NemoChonk-Nano with Omko's IQ3_XXS: MTP drafting, warm start while idle (~45 min)
#   ./fn-bench.sh rev413 MODEL.gguf        # rev 41.3: NemoChonk-Nano with Omko's IQ3_XXS: read-ahead 3/4, more experts, balanced with bias 0.5, warm start (~45 min)
#   ./fn-bench.sh rev412 MODEL.gguf        # rev 41.2: NemoChonk-Nano: the new defaults, Omko's IQ3_XXS / IQ1_M against Q4 (~1 h)
#   ./fn-bench.sh rev411 MODEL.gguf        # rev 41.1: NemoChonk-Nano only: the layer-major rows rev 41 ran out of memory in (~50 min)
#   ./fn-bench.sh rev41 MODEL.gguf         # rev 41: NemoChonk-Nano only: layer-major prompts with read-ahead, q4_0 K/V, 256k (~2.5 h)
#   ./fn-bench.sh rev403 MODEL.gguf        # rev 40.3: NemoChonk-Nano only: room margins, 64k and 4096-token prompts with the room, indexer chunks, second turns (~2.5 h)
#   ./fn-bench.sh rev402 MODEL.gguf        # rev 40.2: NemoChonk-Nano only: the prompt room with exact give-back (~1.5 h)
#   ./fn-bench.sh rev401 MODEL.gguf        # rev 40.1: NemoChonk-Nano only: the fixed prompt room, fast with routing (~1.5 h)
#   ./fn-bench.sh rev40 MODEL.gguf         # rev 40: NemoChonk-Nano only: the prompt room, 128k context, preset candidates (~2.5 h; FN_PARTS)
#   ./fn-bench.sh rev39 MODEL.gguf         # rev 39: NemoChonk-Nano only: speed rows with the USB copy, fixed-text speed and KL (~2 h; FN_PARTS)
#   ./fn-bench.sh rev381 MODEL.gguf        # rev 38.1: NemoChonk speed (read-ahead, fused kernels, reuse, sampling), Flash-Next, Inkling, KL (~2.5 h; FN_PARTS)
#   ./fn-bench.sh rev38 MODEL.gguf         # rev 38 (= rev37 mode): everything so far: Inkling-2, Flash-Next, NemoChonk, KL (~2 h; FN_PARTS)
#   ./fn-bench.sh rev30 MODEL.gguf         # rev 30: the new presets (B = 1, q8_0 KV), quality-exact, mirror + routing, ub 4096, KL (~90 min)
#   ./fn-bench.sh rev29 MODEL.gguf         # rev 29: substitution cache-aware routing (--moe-route-bias), q8_0 KV, ubatch 4096, KL (~75 min)
#   FN_MIRROR=DIR ./fn-bench.sh rev28 MODEL.gguf  # rev 28: a second drive (--moe-mirror): disk test, copy check, decode rows (~50 min)
#   ./fn-bench.sh rev27 MODEL.gguf         # rev 27 on the new llama.cpp base: the presets with the new defaults, KL divergence (~45 min)
#   ./fn-bench.sh rev26 MODEL.gguf         # rev 26: speed under the GPU governor (--gpu-boost, load target), elastic growth (~45 min)
#   ./fn-bench.sh rev25 MODEL.gguf         # rev 25: --moe-overlap, speculative decoding in NVMe mode, the elastic fixes (~50 min)
#   ./fn-bench.sh elastic MODEL.gguf       # Flash-Next elastic expert cache: speed, growth, memory pressure, output (~35 min)
#   ./fn-bench.sh cache MODEL.gguf         # Flash-Next expert cache: cache-aware routing, cache size, KL divergence (~60 min)
#   ./fn-bench.sh dense MODEL.gguf         # VRAM-resident model (Qwen3.8-27B, Inkling-2-Mini): llama-bench sweep
#   ./fn-bench.sh dense-quick MODEL.gguf   # the same model with the defaults only (regression check)
#   ./fn-bench.sh dmmv MODEL.gguf          # mat-vec tuning sweep (rows per workgroup, workgroup size), decode tok/s
#   ./fn-bench.sh quality MODEL.gguf TEXT  # perplexity of each preset on TEXT (wikitext-2 raw works)
#   ./fn-bench.sh clock MODEL.gguf         # Flash-Next balanced under the GPU governor, then at a fixed clock
#   ./fn-bench.sh clock-dense MODEL.gguf   # the same for a VRAM-resident model (llama-bench pp512 / tg128)
#
# Results go to fn-bench-<mode>-<date>.tsv next to this script.  The run is read-only on the model.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mode=${1:?mode: flashnext | cache | elastic | quants | rev415 | rev414 | rev413 | rev412 | rev411 | rev41 | rev403 | rev402 | rev401 | rev40 | rev39 | rev381 | rev25 | rev26 | rev27 | rev28 | rev29 | rev30 | rev32 | rev32-replay | rev33 | rev34 | rev35 | rev36 | rev37 | rev38 | clock | clock-dense | dense | dense-quick | dmmv | quality}
model=${2:?model path}
out="$here/fn-bench-$mode-$(date +%Y%m%d-%H%M%S).tsv"
port=${FN_BENCH_PORT:-8399}
n_gen=${FN_BENCH_NGEN:-128}
. "$here/fn-common.sh"
# rev 29.2: --moe-mirror auto is the default; the rows here use a copy on another drive only where they say so
export LLAMA_ARG_MOE_MIRROR=${LLAMA_ARG_MOE_MIRROR:-off}
fn_protect
fn_watchdog "$here" "$out.watchdog"

# varied text (repeated text would make the expert cache look better than it is)
make_prompt() {
    # rev 41.3: FN_PROMPT_SET=mixed: everyday requests on different subjects, one per seed (for the warm start: its hot
    # list comes from the technical statements below, a real first message is about something else)
    if [ "${FN_PROMPT_SET:-}" = mixed ]; then
        case $(( (${2:-1} - 1) % 4 )) in
            0) echo "Write a Python function that merges overlapping date ranges from a list of (start, end) tuples. Explain the approach, handle empty input and touching ranges, and add a few unit tests." ;;
            1) echo "I have two days in Lisbon in early March with a seven-year-old who gets tired quickly. Suggest a relaxed plan with food stops, and say what to skip if it rains." ;;
            2) echo "Summarize the causes of the Thirty Years' War for a school presentation, in five points, and end with one question the class could discuss." ;;
            3) echo "Schreibe eine freundliche, aber bestimmte E-Mail an meinen Vermieter: Die Heizung in der Wohnung ist seit fünf Tagen kaputt, und auf meine letzten beiden Nachrichten kam keine Antwort." ;;
        esac
        return 0
    fi
    python3 - "$1" "${2:-7}" <<'PY'
import random, sys
random.seed(int(sys.argv[2]))
subj = ["the gearbox", "a heat pump", "the battery pack", "an old diesel engine", "the solar inverter", "a bicycle hub",
        "the water turbine", "a CPU cache", "the suspension", "an electric scooter", "the furnace", "a relay board"]
verb = ["transfers", "stores", "converts", "regulates", "measures", "limits", "balances", "distributes", "wastes", "recovers"]
obj  = ["torque between the shafts", "heat from the outside air", "charge across the cells", "fuel into motion",
        "direct current into alternating current", "pedal force", "the flow of water", "recently used data",
        "shocks from the road", "power to the motor", "energy into the radiators", "current to the coil"]
tail = ["when the load changes quickly", "in cold weather", "after many years of use", "at high speed",
        "under a partial load", "while idling", "during a fault", "with very little loss", "at night", "in summer"]
n = int(sys.argv[1])
out = ["Explain each of the following statements in detail, with examples and numbers where you can."]
for _ in range(n):
    out.append(f"{random.choice(subj).capitalize()} {random.choice(verb)} {random.choice(obj)} {random.choice(tail)}.")
print(" ".join(out))
PY
}

server_pid=
fixed_gpu=
sampler_pid=
# on any exit: no sampler may keep the output pipe open (rev 21: an orphaned sampler kept fn-cache-test.sh's tee waiting
# forever after this script had stopped), and no server may keep its memory
on_exit() {
    [ -n "$sampler_pid" ] && kill "$sampler_pid" 2>/dev/null
    if [ -n "$server_pid" ]; then
        kill "$server_pid" 2>/dev/null; sleep 2; kill -9 "$server_pid" 2>/dev/null
    fi
    [ -n "$fixed_gpu" ] && fn_gpu_unfix
    return 0
}
lt_restore= # rev 26: the governor's load target to put back if the run stops inside the load-target row
restore_gov() { if [ -n "$lt_restore" ]; then fn_gov_load_target $lt_restore > /dev/null || true; lt_restore=; fi; }
trap 'restore_gov; on_exit' EXIT

# one row with the GPU clock fixed through the governor's D-Bus interface, then back to the governor
gpu_fixed_row() { # label, MHz, server args...
    local label=$1 mhz=$2; shift 2
    if fn_gpu_fix "$mhz"; then
        fixed_gpu=1
        echo "# $label: GPU clock fixed at $mhz MHz through cyan-skillfish-governor (D-Bus)"
        server_run "$label" "$@"
        fn_gpu_unfix
        fixed_gpu=
        echo "# $label: GPU clock back to the governor"
    else
        echo "# $label: skipped: could not fix the GPU clock (needs cyan-skillfish-governor-smu with dbus.enabled = true in its config.toml, and permission to call it)"
    fi
}
# stop a process and wait for it, at most ~60 s (a process stuck in the GPU driver ignores even SIGKILL)
stop_pid() { # pid -> 0 once it is gone
    local pid=$1 i
    kill "$pid" 2>/dev/null || true
    for i in $(seq 1 60); do
        kill -0 "$pid" 2>/dev/null || { wait "$pid" 2>/dev/null || true; return 0; }
        [ "$i" = 20 ] && kill -9 "$pid" 2>/dev/null
        sleep 1
    done
    return 1
}

# the lowest MemAvailable (MiB) logged during a row's requests
lowest_mem_of() { # label
    awk '$3 ~ /^[0-9]+$/ { if (m == "" || $3 < m) m = $3 } END { print m }' "$out.$1.gpu" 2>/dev/null
}

# $out.SUFFIX of this run, else the newest one of an earlier `cache` run in this folder (FN_CACHE_PARTS without rows)
latest() { # suffix
    if [ -s "$out.$1" ]; then echo "$out.$1"; return; fi
    ls -t "$here"/fn-bench-"$mode"-*.tsv."$1" 2>/dev/null | head -n 1 || true
}

server_run() { # label, server args... -> one TSV row
    local label=$1; shift
    echo "# $label: $(fn_wait_mem) MiB available before start" | tee -a "$out.mem"
    # a server left over from an interrupted run would answer instead of ours
    while curl -s "localhost:$port/health" > /dev/null 2>&1; do port=$((port + 1)); done
    "$here/llama-server" -m "$model" --port "$port" --no-webui -np 1 -lv 4 "$@" > "$out.$label.log" 2>&1 &
    local pid=$!
    server_pid=$pid
    for _ in $(seq 1 600); do
        curl -s "localhost:$port/health" 2>/dev/null | grep -q ok && break
        kill -0 $pid 2>/dev/null || {
            local rc=0; wait $pid || rc=$?
            echo -e "$label\tFAILED\texit $rc (137 = killed, e.g. out of memory: check 'journalctl -k | grep -i oom')\t$(tail -n 2 "$out.$label.log" | tr '\n\t' '  ')" | tee -a "$out"
            return; }
        sleep 1
    done
    # rev 41.4: FN_IDLE_S=N: a pause before the first request (--moe-warm idle works in it)
    [ "${FN_IDLE_S:-0}" -gt 0 ] && sleep "$FN_IDLE_S"
    local prompt seed=0 gpu_pid
    rm -f "$out.$label.gpu"
    fn_gpu_sample "$out.$label.gpu" > /dev/null 2>&1 &
    gpu_pid=$!
    sampler_pid=$gpu_pid
    # FN_ROW_HOOK: a command run alongside this row's requests (e.g. fn-memhog.py), stopped after them
    local hook_pid=
    if [ -n "${FN_ROW_HOOK:-}" ]; then
        bash -c "$FN_ROW_HOOK" > "$out.$label.hook" 2>&1 &
        hook_pid=$!
    fi
    local res stuck= runs="warm 1 2"
    # rev 39: FN_BENCH_RUNS=3 adds a third timed request (the replies differ from run to run, so more of them help)
    [ "${FN_BENCH_RUNS:-2}" -ge 3 ] && runs="warm 1 2 3"
    # rev 40: FN_BENCH_RUNS=1 for the very long prompts (a warm-up and one timed request)
    [ "${FN_BENCH_RUNS:-2}" = 1 ] && runs="warm 1"
    for run in $runs; do
        seed=$((seed + 1))
        prompt=$(make_prompt "${FN_PROMPT_SENTENCES:-24}" "$seed")
        # a hung server must not stall the whole run (rev 21: balanced-cache+1024 waited forever)
        # rev 23: through the chat endpoint (chat template), so the model answers instead of continuing the list of
        # sentences (rev 22: quality's replies looped, 44-72% distinct 4-word sequences)
        # rev 38.1: FN_REQ_STUDIO=1 samples as Studio does for NemoChonk (top_k 0, top_p 0.95, min_p 0.01, temperature 0.7)
        res=$(python3 -c "
import json, sys
r = {'messages': [{'role': 'user', 'content': sys.argv[1]}], 'max_tokens': int(sys.argv[2]), 'temperature': 0,
     'cache_prompt': sys.argv[4] == '1', 'ignore_eos': True}
if sys.argv[3] == '1':
    r.update({'temperature': 0.7, 'top_k': 0, 'top_p': 0.95, 'min_p': 0.01, 'seed': 42})
print(json.dumps(r))
" "$prompt" "$n_gen" "${FN_REQ_STUDIO:-0}" "${FN_REQ_FOLLOWUP:-0}" |
        curl -s --max-time "${FN_REQ_TIMEOUT_S:-600}" "localhost:$port/v1/chat/completions" -H 'Content-Type: application/json' -d @- |
        python3 -c "
import sys, json
try:
    r = json.load(sys.stdin); t = r['timings']
    m = r['choices'][0]['message']
    txt = ((m.get('reasoning_content') or '') + '\\n' + (m.get('content') or '')).strip()
    open(sys.argv[3], 'w').write(txt)
    d = ('\tdraft %d/%d' % (t['draft_n_accepted'], t['draft_n'])) if t.get('draft_n') else ''
    print('%s\t%s\t%.2f\t%d\t%.2f\t%d%s' % (sys.argv[1], sys.argv[2], t['prompt_per_second'], t['prompt_n'], t['predicted_per_second'], t['predicted_n'], d))
except Exception as e:
    print('%s\t%s\tFAILED\t%s' % (sys.argv[1], sys.argv[2], str(r.get('error', e) if 'r' in dir() and isinstance(r, dict) else e)[:200]))
" "$label" "$run" "$out.$label.$run.txt") || true
        echo "$res" | tee -a "$out"
        # rev 40.3: FN_REQ_FOLLOWUP=1: a second turn of the same chat (the prompt, the reply, a short question), as Studio
        # sends it. Its prompt_n says how many tokens the server processed again: with the prompt cache and the context
        # checkpoints only the reply and the question; the whole chat when the recurrent state could not be restored
        if [[ $res != *FAILED* && ${FN_REQ_FOLLOWUP:-0} == 1 ]]; then
            local res2
            res2=$(python3 -c "
import json, sys
r = {'messages': [{'role': 'user', 'content': sys.argv[1]},
                  {'role': 'assistant', 'content': open(sys.argv[3], errors='replace').read()},
                  {'role': 'user', 'content': 'Thanks. Now say in one sentence what the text above was about.'}],
     'max_tokens': int(sys.argv[2]), 'temperature': 0, 'cache_prompt': True, 'ignore_eos': True}
print(json.dumps(r))
" "$prompt" "$n_gen" "$out.$label.$run.txt" |
            curl -s --max-time "${FN_REQ_TIMEOUT_S:-600}" "localhost:$port/v1/chat/completions" -H 'Content-Type: application/json' -d @- |
            python3 -c "
import sys, json
try:
    r = json.load(sys.stdin); t = r['timings']
    print('%s\t%s\t%.2f\t%d\t%.2f\t%d\tturn2 first token after %.0f ms, %d prompt tokens cached' % (sys.argv[1], sys.argv[2],
          t['prompt_per_second'], t['prompt_n'], t['predicted_per_second'], t['predicted_n'], t['prompt_ms'], t.get('cache_n', -1)))
except Exception as e:
    print('%s\t%s\tFAILED\t%s' % (sys.argv[1], sys.argv[2], str(e)[:200]))
" "$label+turn2" "$run") || true
            echo "$res2" | tee -a "$out"
        fi
        if [[ $res == *FAILED* ]]; then
            if kill -0 $pid 2>/dev/null; then
                echo "# $label: no answer within ${FN_REQ_TIMEOUT_S:-600} s or an empty answer; the server is still running, stopping this row"
            else
                echo "# $label: the server exited during the request; stopping this row"
            fi
            echo "#   last lines of its log:"; tail -n 4 "$out.$label.log" | cut -c1-240 | sed 's/^/#     /'
            break
        fi
    done
    kill $gpu_pid 2>/dev/null || true; wait $gpu_pid 2>/dev/null || true; sampler_pid=
    if [ -n "$hook_pid" ]; then
        wait $hook_pid 2>/dev/null || true
        sed 's/^/    /' "$out.$label.hook"
    fi
    # the decode speed depends on the text (its routing): a reply stuck in a loop hits the cache more often
    python3 - "$out.$label" <<'PY' || true
import sys, os
res = []
for run in ("warm", "1", "2", "3"):
    f = f"{sys.argv[1]}.{run}.txt"
    if not os.path.exists(f):
        continue
    w = open(f, errors="replace").read().split()
    g = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    res.append(f"{run} {100.0 * len(set(g)) / len(g):.0f}%" if g else f"{run} -")
if res:
    print("    generated text, distinct 4-word sequences (low = repeating): " + ", ".join(res))
PY
    if ! stop_pid $pid; then
        echo "# $label: the server does not exit even after SIGKILL (state $(ps -o stat= -p $pid 2>/dev/null)): it is most likely stuck"
        echo "#   in the GPU driver. Check 'journalctl -k -b | grep -iE \"amdgpu|ring|timeout|reset\" | tail'; a reboot frees it."
        echo "#   Stopping the run here; the results so far are kept."
        server_pid=
        exit 3
    fi
    server_pid=
    gov_unpin
    # rev 28: the copy on the second drive
    { grep -hE "flashnext mirror" "$out.$label.log" 2>/dev/null || true; } | sed 's/^[0-9. ]*[IW] [a-z_]*: /    /' | tail -n 4 || true
    # rev 26: the GPU boost's state
    { grep -hE "flashnext GPU boost" "$out.$label.log" 2>/dev/null || true; } | sed 's/^[0-9. ]*I llama_moe_cache: /    /' | tail -n 3 || true
    # the elastic cache's resizes, and its summary (written when the server exits)
    if grep -q "flashnext elastic cache" "$out.$label.log" 2>/dev/null; then
        { grep -E "flashnext elastic cache: (MemAvailable|before|room for|[0-9]+ shrinks)|flashnext prompt room: [0-9]" "$out.$label.log" || true; } |
            sed 's/^[0-9. ]*I llama_moe_cache: /    /' | tail -n 12 || true
    fi
    echo "    $(fn_gpu_summary "$out.$label.gpu")"
    grep -E "flashnext|llama_moe_cache|MoE cache|ggml_sched timing|GPU replay" "$out.$label.log" | sed "s/^/    /" || true
}

# replay the recorded routing of rows through other expert cache policies and sizes (fn-cache-sim.py)
run_sim() { # row labels...
    local t tr
    for t in "$@"; do
        tr=$(latest "$t.trace")
        if [ -n "$tr" ]; then
            echo "# $t: the recorded routing replayed through other expert cache policies (fn-cache-sim.py, $(basename "$tr"))"
            python3 "$here/fn-cache-sim.py" "$tr" --log "${tr%.trace}.log" 2>&1 | sed "s/^/    /" || true
        fi
    done
}

# expert cache size a server row ended up with ("preset ...: ..., expert cache N MiB")
cache_mib_of() { # label
    local f; f=$(latest "$1.log")
    if [ -n "$f" ]; then
        sed -n 's/.*flashnext: preset .*expert cache \([0-9]*\) MiB.*/\1/p' "$f" 2>/dev/null | head -n 1
    fi
}

# KL divergence: decodes fn-kld-text.txt one token at a time (as in generation, so cache-aware routing applies) and
# compares each run's next-token distributions with the reference run's
kld_run() { # label, env and llama-perplexity args... (env as VAR=value before the args)
    local label=$1; shift
    local envs=()
    while [ $# -gt 0 ] && [[ $1 == *=* ]] && [[ $1 != -* ]]; do envs+=("$1"); shift; done
    fn_wait_mem > /dev/null
    local t0=$SECONDS
    env "${envs[@]}" timeout -k 30 "${FN_KLD_TIMEOUT_S:-2400}" "$here/llama-perplexity" -m "$model" --nvme-mode on --nvme-ubatch 1 -f "$here/${FN_KLD_TEXT:-fn-kld-text.txt}" \
        -c "${FN_KLD_CTX:-512}" --chunks "${FN_KLD_CHUNKS:-2}" -lv 4 "$@" > "$out.kld-$label.log" 2>&1 || true
    gov_unpin > /dev/null
    echo "    $label: $(( SECONDS - t0 )) s, ${envs[*]:-} $*" | sed "s|$out|OUT|g"
}

kld_table() { # labels...
    python3 - "$out" "$@" <<'PY'
import re, sys
out, labels = sys.argv[1], sys.argv[2:]
num = r"([-+\w.]+)"
pat = {"kld": r"Mean\s+KLD:\s+" + num + r"\s+±\s+" + num, "k99": r"99\.0%\s+KLD:\s+" + num,
       "top": r"Same top p:\s+" + num + r"\s+±\s+" + num, "ppl": r"Mean PPL\(Q\)/PPL\(base\)\s+:\s+" + num + r"\s+±\s+" + num,
       "aware": r"cache-aware routing: \d+ of \d+ selected experts \(([\d.]+)%\) not loaded",
       "route": r"flashnext route: \d+ of \d+ kept experts \(([\d.]+)%\) replaced.*?displaced router weight ([\d.]+)%"}
print("    %-30s %16s %9s %16s %18s %11s %16s" % ("vs the full model", "mean KLD", "99% KLD", "same top token", "PPL ratio", "not loaded", "substituted/wt"))
for l in labels:
    try:
        t = open(f"{out}.kld-{l}.log", errors="replace").read()
    except OSError:
        continue
    m = {k: re.findall(v, t) for k, v in pat.items()}
    if not m["kld"]:
        print("    %-30s failed, see %s.kld-%s.log" % (l, out.rsplit("/", 1)[-1], l)); continue
    def last(k, n):
        v = m[k][-1] if m[k] else ("?",) * n
        return (v,) if isinstance(v, str) else v
    kld, top, ppl, k99 = last("kld", 2), last("top", 2), last("ppl", 2), last("k99", 1)[0]
    aware = (m["aware"][-1] + "%") if m["aware"] else "-"
    route = ("%s%% / %s%%" % m["route"][-1]) if m["route"] else "-"
    print("    %-30s %8s ± %5s %9s %8s ± %5s%% %9s ± %6s %11s %16s" % (l, kld[0], kld[1], k99, top[0], top[1], ppl[0], ppl[1], aware, route))
PY
}

# rev 32: the folder on a mounted USB drive with a copy of the model (as --moe-mirror auto finds it), empty if none
find_usb_copy() {
    local first=$model want want_size tgt src d
    want=$(basename "$first"); want_size=$(stat -L -c %s "$first" 2>/dev/null || echo 0)
    while read -r tgt src; do
        case "$src" in /dev/*) ;; *) continue ;; esac
        tgt=$(printf '%b' "$tgt")
        readlink -f "/sys/class/block/$(basename "$src")" 2>/dev/null | grep -q /usb || continue
        for d in "$tgt/models" "$tgt"/models/*/ "$tgt"; do
            d=${d%/}
            if [ -f "$d/$want" ] && [ "$(stat -c %s "$d/$want")" = "$want_size" ]; then echo "$d"; return 0; fi
        done
    done < <(findmnt -rn -o TARGET,SOURCE 2>/dev/null)
    return 0
}

# rev 32: one row with the CPU governor "performance", then back to what it was
cpu_gov_saved=
cpu_perf_row() { # label, server args...
    local label=$1; shift
    if [ "${FN_CPU_GOV:-1}" = 0 ]; then echo "# $label: skipped (FN_CPU_GOV=0)"; return; fi
    if [ -z "$(fn_cpu_gov)" ]; then echo "# $label: skipped: no cpufreq"; return; fi
    if [ "$(fn_cpu_gov)" = performance ]; then echo "# $label: skipped: the CPU governor is already performance"; return; fi
    cpu_gov_saved=$(fn_cpu_gov_save)
    if fn_cpu_gov_set performance; then
        echo "# $label: CPU governor performance ($(fn_cpu_gov_info))"
        server_run "$label" "$@"
        fn_cpu_gov_restore "$cpu_gov_saved"
        echo "# $label: CPU governor back to $(fn_cpu_gov)"
    else
        fn_cpu_gov_restore "$cpu_gov_saved"
        echo "# $label: skipped: could not set the CPU governor to performance (needs sudo without a password prompt:"
        echo "#   fn-rev32-test.sh asks once at its start; or the governor is not offered: $(fn_cpu_gov_info))"
    fi
    cpu_gov_saved=
}

# rev 32: decode ms per token, prompt speed, where the time goes and the replay counts of rows
kld_speed() { # labels...: decode time per token of KL runs (a fixed text, one token at a time: comparable between runs)
    local l f
    printf '    %-26s %-78s %-9s %s\n' "fixed-text decode" "ms per token" "hit rate" "from the USB copy"
    for l in "$@"; do
        f="$out.kld-$l.log"
        [ -f "$f" ] || continue
        printf '    %-26s %-78s %-9s %s\n' "$l" \
            "$( { grep -h "decode per token" "$f" || true; } | tail -n 1 | sed 's/.*per token: //; s/ (output.*//' | cut -c1-78)" \
            "$( { grep -h "ubatch <= 8: .*hit rate" "$f" || true; } | tail -n 1 | sed 's/.*hit rate = \([0-9.]*%\).*/\1/')" \
            "$( { grep -h "flashnext mirror: .*read from the copy" "$f" || true; } | tail -n 1 | sed 's/.*(\([0-9.]*%\)).*/\1/')"
    done
}

rev32_summary() { # labels...
    python3 - "$out" "$@" <<'PY'
import re, sys, os
out, labels = sys.argv[1], sys.argv[2:]
rows = {}
for line in open(out, errors="replace"):
    f = line.rstrip("\n").split("\t")
    if len(f) >= 6 and f[1] in ("1", "2", "3"):
        try:
            rows.setdefault(f[0], []).append((float(f[2]), int(f[3]), float(f[4]), int(f[5])))
        except ValueError:
            pass
print("    %-30s %9s %8s %9s  %s" % ("row", "ms/token", "tok/s", "prompt/s", "decode per token (last request) | GPU replay"))
for l in labels:
    r = rows.get(l)
    if not r:
        if os.path.exists(f"{out}.{l}.log"):
            print("    %-30s failed or no rows" % l)
        continue
    tg = sum(x[2] for x in r)/len(r); pp = sum(x[0] for x in r)/len(r)
    try:
        t = open(f"{out}.{l}.log", errors="replace").read()
    except OSError:
        t = ""
    d = re.findall(r"flashnext decode per token: ([^\n]*)", t)
    rp = re.findall(r"GPU replay: \d+ graphs, \d+ replayed \(([\d.]+)%\)", t)
    print("    %-30s %9.1f %8.2f %9.1f  %s%s" % (l, 1000.0/tg if tg > 0 else 0, tg, pp, (d[-1][:110] if d else "-"),
          (" | replayed %s%%" % rp[-1]) if rp else ""))
PY
}

# rev 32: are two rows' greedy replies the same (the replay must not change the output)
same_text() { # label-a label-b
    local run a b n=0 same=0
    for run in 1 2; do
        a="$out.$1.$run.txt"; b="$out.$2.$run.txt"
        [ -s "$a" ] && [ -s "$b" ] || continue
        n=$((n + 1)); cmp -s "$a" "$b" && same=$((same + 1))
    done
    if [ $n = 0 ]; then echo "#   $1 vs $2: no replies to compare"
    elif [ $same = $n ]; then echo "#   $1 vs $2: the replies are identical ($n of $n)"
    else echo "#   $1 vs $2: the replies DIFFER ($same of $n identical)"; fi
}

# rev 38: a server killed by the watchdog (SIGKILL) cannot hand the GPU back to the governor: its boost leaves the
# performance mode on, and the rows after it ran pinned at 2000 MHz (rev 37's run ended with "pinned true")
gov_unpin() {
    if [ "$(fn_gov_get Enabled)" = true ]; then
        fn_gpu_unfix
        echo "# the GPU governor was left in performance mode (a killed process?): switched back"
    fi
}

smoke_run() { # rev 38.1: label, server args...: three questions with known answers through the chat endpoint
    local label=$1; shift
    echo "# $label: $(fn_wait_mem) MiB available before start"
    while curl -s "localhost:$port/health" > /dev/null 2>&1; do port=$((port + 1)); done
    "$here/llama-server" -m "$model" --port "$port" --no-webui -np 1 -lv 4 "$@" > "$out.$label.log" 2>&1 &
    local pid=$! ok=0 q a e r
    server_pid=$pid
    for _ in $(seq 1 900); do
        curl -s "localhost:$port/health" 2>/dev/null | grep -q ok && { ok=1; break; }
        kill -0 $pid 2>/dev/null || break
        sleep 1
    done
    if [ $ok = 1 ]; then
        local pass=0
        for q in "What is the capital of France? Answer with one word.|paris" "What is 17 * 23? Answer with the number only.|391" \
                 "Translate to German: The cat sleeps on the warm windowsill.|katze"; do
            a=${q%|*}; e=${q##*|}
            r=$(python3 -c 'import json,sys; print(json.dumps({"messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":512,"temperature":0,"chat_template_kwargs":{"reasoning_effort":"low"}}))' "$a" |
                curl -s --max-time "${FN_REQ_TIMEOUT_S:-600}" "localhost:$port/v1/chat/completions" -H 'Content-Type: application/json' -d @- |
                python3 -c 'import json,sys
try:
    r=json.load(sys.stdin); m=r["choices"][0]["message"]; t=r.get("timings",{})
    print(((m.get("content") or "").strip().replace("\n"," ")[:160]) + "  [gen %d tok @ %.2f tok/s]" % (t.get("predicted_n",0), t.get("predicted_per_second",0)))
except Exception as ex:
    print("FAILED", ex)' 2>&1)
            if echo "$r" | grep -qi "$e"; then pass=$((pass + 1)); echo "#   $label PASS: $r"; else echo "#   $label FAIL ($a): $r"; fi
        done
        echo "#   $label: $pass/3 answers right"
    else
        echo "#   $label: the server did not start: $(tail -n 2 "$out.$label.log" | tr '\n' ' ' | cut -c1-200)"
    fi
    stop_pid $pid || true
    server_pid=
    gov_unpin
}

case "$mode" in
quants)
    # two quants of the same model against each other (fn-quant-test.sh explains the parts). Everything runs in the order
    # A B B A or A B, both files under the same conditions; fn-quant-tasks.py asks the tasks and writes the comparison
    parts=" ${FN_PARTS:-speed long tasks kl} "
    part() { [[ $parts == *" $1 "* ]]; }
    printf 'label\trun\tpp_tok_s\tpp_n\ttg_tok_s\ttg_n\n' > "$out"
    export GGML_SCHED_TIMING=128
    export FN_BENCH_RUNS=${FN_BENCH_RUNS:-3}
    # the KLD reference is ~0.5 GB, an interrupted run must not leave it here
    trap 'restore_gov; on_exit; rm -f "$out".*.hot "$out".kld-ref-*.bin' EXIT
    echo "# GPU governor: $(fn_gov_status)"
    q_files=("${FN_OMKO:?}" "${FN_ISTA:?}"); q_tags=(omko ista); q_names=("${FN_NAME_A:-Omko IQ3_XXS}" "${FN_NAME_B:-ISTA IQ3_S}")
    export LLAMA_ARG_MOE_MIRROR=auto
    for i in 0 1; do
        model=${q_files[$i]}; u=$(find_usb_copy)
        echo "# ${q_tags[$i]} = ${q_names[$i]}: $model ($(( $(stat -L -c %s "$model") / 1000000 )) MB)${u:+, copy on the USB drive}"
        [ -n "$u" ] || LLAMA_ARG_MOE_MIRROR=off
    done
    if [ $LLAMA_ARG_MOE_MIRROR = auto ]; then echo "# both files are read from the USB copy too"
    else echo "# not both files have a copy in <USB drive>/models: every row reads the M.2 drive only (slower than with the copy, but fair)"; fi
    use() { model=${q_files[$1]}; t=${q_tags[$1]}; export FLASHNEXT_HOT_LIST="$out.$t.hot"; } # the lists your server uses stay as they are
    task_run() { # label, server args...
        local label=$1 ok=0; shift
        echo "# $label: $(fn_wait_mem) MiB available before start"
        while curl -s "localhost:$port/health" > /dev/null 2>&1; do port=$((port + 1)); done
        "$here/llama-server" -m "$model" --port "$port" --no-webui -np 1 -lv 4 "$@" > "$out.$label.log" 2>&1 &
        local pid=$!
        server_pid=$pid
        for _ in $(seq 1 600); do
            curl -s "localhost:$port/health" 2>/dev/null | grep -q ok && { ok=1; break; }
            kill -0 $pid 2>/dev/null || break
            sleep 1
        done
        if [ $ok = 1 ]; then
            python3 "$here/fn-quant-tasks.py" ask "$port" "$label" "$out.$label.json" --effort "${FN_TASK_EFFORT:-low}" \
                --max-tokens "${FN_TASK_TOKENS:-3000}" --timeout "${FN_REQ_TIMEOUT_S:-600}" || true
        else
            echo "#   $label: the server did not start: $(tail -n 2 "$out.$label.log" | tr '\n' ' ' | cut -c1-200)"
        fi
        stop_pid $pid || { server_pid=; echo "# $label: the server cannot be stopped, a reboot frees it"; exit 3; }
        server_pid=
        gov_unpin
    }
    if part speed; then
        for x in 0:1 1:1 1:2 0:2; do
            use ${x%:*}
            server_run "$t-quality${x#*:}"  --nvme-mode on --moe-preset quality
            server_run "$t-balanced${x#*:}" --nvme-mode on --moe-preset balanced
        done
    fi
    if part long; then
        for i in 1 0; do
            use $i
            FN_BENCH_RUNS=${FN_LONG_RUNS:-2} FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-760} n_gen=64 \
                server_run "$t-64k1" --nvme-mode on --moe-preset quality -c 65536
        done
    fi
    if part tasks; then
        for i in 0 1; do use $i; task_run "$t-tasks" --nvme-mode on --moe-preset quality -c 32768; done
    fi
    if part kl && [ -x "$here/llama-perplexity" ]; then
        export FN_KLD_CHUNKS=${FN_KLD_CHUNKS:-4}
        ncr=FLASHNEXT_HOST_RESERVE_MIB=${FN_NC_KLD_RESERVE_MIB:-768}
        # with the router's own experts a batch gives nearly the same KLD as one token at a time (0.1997 against 0.1999 on a
        # small model) and is much faster. The presets run one token at a time: their routing only applies while decoding
        ex=(FLASHNEXT_NC_EXACT=1 --moe-preset quality-exact -b 512 --nvme-ubatch 512)
        klr=()
        echo "# KLD against Q4 with the router's own experts, $FN_KLD_CHUNKS x 512 tokens of each text"
        for x in text code; do
            export FN_KLD_TEXT=fn-kld-$x.txt
            kl_base="$out.kld-ref-$x.bin"
            model=${FN_NEMOCHONK:?}; export FLASHNEXT_HOT_LIST="$out.ref.hot"
            kld_run "ref-$x" "$ncr" "${ex[@]}" --kl-divergence-base "$kl_base"
            [ -s "$kl_base" ] || { echo "# no reference for $x: $(tail -n 2 "$out.kld-ref-$x.log" | tr '\n' ' ' | cut -c1-200)"; continue; }
            kv=(--kl-divergence-base "$kl_base" --kl-divergence)
            for i in 0 1; do use $i; kld_run "$t-exact-$x"    "$ncr" "${ex[@]}" "${kv[@]}"; done
            for i in 1 0; do use $i; kld_run "$t-quality-$x"  "$ncr" --moe-preset quality -b 512 "${kv[@]}"; done
            for i in 0 1; do use $i; kld_run "$t-balanced-$x" "$ncr" --moe-preset balanced -b 512 "${kv[@]}"; done
            for k in exact quality balanced; do klr+=("omko-$k-$x" "ista-$k-$x"); done
            rm -f "$kl_base"
        done
        if [ ${#klr[@]} -gt 0 ]; then
            kld_table "${klr[@]}" || true
            kld_speed "${klr[@]}"
        fi
    fi
    echo "# memory (the launcher's split) and the lowest MemAvailable of each row"
    for f in "$out".*-quality1.log "$out".*-64k1.log; do
        [ -f "$f" ] || continue
        l=${f#"$out".}
        echo "    ${l%.log}: $( { grep -h "flashnext: NVMe mode for" "$f" || true; } | head -n 1 | sed 's/.*: \([0-9.]* GiB weights\)/\1/' | cut -c1-120), lowest $( { grep -ho "lowest MemAvailable seen [0-9]* MiB" "$f" || echo "? ?"; } | tail -n 1 | sed 's/.*seen //')"
    done
    python3 "$here/fn-quant-tasks.py" report "$out" "omko=${q_names[0]}" "ista=${q_names[1]}" || true
    ;;
flashnext)
    printf 'label\trun\tpp_tok_s\tpp_n\ttg_tok_s\ttg_n\n' > "$out"
    # rev 7 defaults: O_DIRECT reads, prompt batch 2048 for fast and balanced (rev 6: +42% on a ~1400-token prompt)
    # where each decode graph spends its time (scheduler phases), logged every 128 graphs (a graph is one decode token or prompt batch)
    export GGML_SCHED_TIMING=128
    # balanced reads 2 predicted experts per layer ahead by default (ms per token without -> with: rev 14 245 -> 233,
    # rev 15 237 -> 237, rev 16 238 -> 234); quality (293 -> 285, then 295 -> 315) and fast (175 -> 185) do not
    # the balanced and quality rows record their expert routing (LLAMA_MOE_CACHE_TRACE) for fn-cache-sim.py;
    # cache-aware routing and the KL divergence of the presets: ./fn-cache-test.sh (fn-bench.sh cache)
    LLAMA_MOE_CACHE_TRACE="$out.balanced-default.trace" server_run "balanced-default" --nvme-mode on --moe-preset balanced
    FN_PROMPT_SENTENCES=110 n_gen=32 server_run "long-default" --nvme-mode on --moe-preset balanced
    # the other presets (quality keeps prompt batch 1024 for its 64k context)
    server_run "fast" --nvme-mode on --moe-preset fast
    LLAMA_MOE_CACHE_TRACE="$out.quality.trace" server_run "quality" --nvme-mode on --moe-preset quality
    # replay the recorded routing through other cache policies and sizes
    run_sim balanced-default quality
    # opt-in: FN_GPU_FIXED_MHZ=2000 adds balanced with the GPU clock fixed through the governor's D-Bus interface
    if [ -n "${FN_GPU_FIXED_MHZ:-}" ]; then
        gpu_fixed_row "balanced-gpu-fixed" "$FN_GPU_FIXED_MHZ" --nvme-mode on --moe-preset balanced
    fi
    # opt-in: FN_GPU_OPS=1 adds the Vulkan perf logger row (GPU time per op over a whole server run)
    if [ -n "${FN_GPU_OPS:-}" ]; then
    GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_SHAPES=1 GGML_VK_PERF_LOGGER_FREQUENCY=1000000000 server_run "balanced-gpu-ops" --nvme-mode on --moe-preset balanced
    if grep -q "^Vulkan Timings:" "$out.balanced-gpu-ops.log"; then
        echo "# balanced-gpu-ops: GPU time per op over the whole server run (3 prompts + 384 decode tokens), per token, top 30"
        awk '/^Vulkan Timings:/{blk=""} {blk=blk $0 "\n"} END{printf "%s", blk}' "$out.balanced-gpu-ops.log" |
        python3 -c '
import re, sys
rows = []
for l in sys.stdin:
    m = re.match(r"(.*?): (\d+) x ([\d.e+]+) us = ([\d.e+]+) us", l.strip())
    if m:
        rows.append((float(m.group(4)), int(m.group(2)), float(m.group(3)), m.group(1)))
rows.sort(reverse=True)
tok = 387.0
print("    total %.1f ms GPU per token (%d ops per token)" % (sum(r[0] for r in rows)/1e3/tok, sum(r[1] for r in rows)/tok))
for t, n, per, name in rows[:30]:
    print("    %7.2f ms/token %7.1f x %8.2f us  %s" % (t/1e3/tok, n/tok, per, name[:150]))
' || true
    fi
    fi
    ;;
rev32)
    # rev 32: quality and quality-exact with prompt batch 2048 (was 1024); a cap on the router weight substitution
    # routing may displace (--moe-route-cap) and protected top ranks (--moe-route-protect); the GPU replay experiment
    # (--moe-gpu-replay on: recorded Vulkan command buffers submitted again for each token); quality-exact with the
    # copy on a USB drive; the CPU governor "performance" against the default; then the KL divergence, where the
    # replay rows must equal their rows without it (quality-exact exactly: it has no routing)
    printf 'label\trun\tpp_tok_s\tpp_n\ttg_tok_s\ttg_n\n' > "$out"
    export GGML_SCHED_TIMING=128
    echo "# GPU governor: $(fn_gov_status)"
    echo "# CPU governor: $(fn_cpu_gov_info)"
    trap 'restore_gov; [ -n "$cpu_gov_saved" ] && fn_cpu_gov_restore "$cpu_gov_saved"; on_exit' EXIT
    usb=${FN_MIRROR:-$(find_usb_copy)}
    [ -n "$usb" ] && echo "# copy on a USB drive: $usb" || echo "# no copy of the model on a USB drive (<drive>/models): no mirror rows"
    server_run   "balanced"                  --nvme-mode on --moe-preset balanced
    server_run   "balanced-replay"           --nvme-mode on --moe-preset balanced --moe-gpu-replay on
    cpu_perf_row "balanced-cpuperf"          --nvme-mode on --moe-preset balanced
    server_run   "quality"                   --nvme-mode on --moe-preset quality
    server_run   "quality-replay"            --nvme-mode on --moe-preset quality --moe-gpu-replay on
    cpu_perf_row "quality-cpuperf"           --nvme-mode on --moe-preset quality
    server_run   "quality-cap10"             --nvme-mode on --moe-preset quality --moe-route-cap 0.10
    server_run   "quality-cap06"             --nvme-mode on --moe-preset quality --moe-route-cap 0.06
    server_run   "quality-protect2"          --nvme-mode on --moe-preset quality --moe-route-protect 2
    server_run   "quality-exact"             --nvme-mode on --moe-preset quality-exact
    server_run   "quality-exact-replay"      --nvme-mode on --moe-preset quality-exact --moe-gpu-replay on
    if [ -n "$usb" ]; then
        server_run "quality-exact-mirror"        --nvme-mode on --moe-preset quality-exact --moe-mirror "$usb"
        server_run "quality-exact-mirror-replay" --nvme-mode on --moe-preset quality-exact --moe-mirror "$usb" --moe-gpu-replay on
        cpu_perf_row "quality-exact-mirror-replay-cpuperf" --nvme-mode on --moe-preset quality-exact --moe-mirror "$usb" --moe-gpu-replay on
    fi
    # a ~5000-token prompt: the new prompt batch 2048 against the old 1024
    FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-380} n_gen=32 server_run "quality-long"        --nvme-mode on --moe-preset quality
    FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-380} n_gen=32 server_run "quality-long-ub1024" --nvme-mode on --moe-preset quality --nvme-ubatch 1024
    echo "# GPU replay: the greedy replies with and without it (quality-exact has no routing, so they must match)"
    same_text quality-exact quality-exact-replay
    [ -n "$usb" ] && same_text quality-exact-mirror quality-exact-mirror-replay
    same_text quality quality-replay
    echo "#   (quality and balanced route by what is cached, which depends on timing: their replies may differ either way)"
    echo "# summary (ms/token from the TSV, runs 1 and 2)"
    rows=(balanced balanced-replay balanced-cpuperf quality quality-replay quality-cpuperf quality-cap10 quality-cap06 quality-protect2
          quality-exact quality-exact-replay quality-exact-mirror quality-exact-mirror-replay quality-exact-mirror-replay-cpuperf
          quality-long quality-long-ub1024)
    rev32_summary "${rows[@]}" || true
    for l in quality quality-cap10 quality-cap06 quality-protect2; do
        f=$(latest "$l.log"); [ -n "$f" ] || continue
        r=$(grep -h "flashnext route: [0-9]" "$f" 2>/dev/null | tail -n 1 | sed 's/.*flashnext route: //' || true)
        echo "#   $l: route ${r:--}"
    done
    for l in quality quality-exact quality-long; do
        f=$(latest "$l.log"); [ -n "$f" ] || continue
        echo "#   $l: $(grep -ho "batch [0-9]*/[0-9]*, ctx [0-9]*, expert cache [0-9]* MiB" "$f" | head -n 1)"
    done
    if [ -x "$here/llama-perplexity" ]; then
        kctx=${FN_KLD_CTX:-512}
        echo "# KL divergence, ${FN_KLD_CHUNKS:-2} x $kctx tokens of fn-kld-text.txt, one sequence decoded one token at a time"
        kl_base="$out.kld-ref.bin"
        kld_run ref --moe-preset quality-exact --moe-dynamic-k off --moe-cache-aware 0 -ctk f16 -ctv f16 -b "$kctx" --kl-divergence-base "$kl_base"
        if [ -s "$kl_base" ]; then
            kb=(-b "$kctx" --kl-divergence-base "$kl_base" --kl-divergence)
            kld_run quality              --moe-preset quality "${kb[@]}"
            kld_run quality-replay       --moe-preset quality --moe-gpu-replay on "${kb[@]}"
            kld_run quality-cap10        --moe-preset quality --moe-route-cap 0.10 "${kb[@]}"
            kld_run quality-cap06        --moe-preset quality --moe-route-cap 0.06 "${kb[@]}"
            kld_run quality-protect2     --moe-preset quality --moe-route-protect 2 "${kb[@]}"
            kld_run quality-exact        --moe-preset quality-exact "${kb[@]}"
            kld_run quality-exact-replay --moe-preset quality-exact --moe-gpu-replay on "${kb[@]}"
            kld_table quality quality-replay quality-cap10 quality-cap06 quality-protect2 quality-exact quality-exact-replay || true
            for l in quality-replay quality-exact-replay; do
                g=$(grep -h "GPU replay:" "$out.kld-$l.log" 2>/dev/null | tail -n 1 | sed 's/.*GPU replay: //' || true)
                echo "    $l: ${g:-no replay line (the option did not take effect?)}"
            done
            # the per-chunk rows and the summary, with and without the replay
            a=$( { grep -hE "^ +[0-9]+ +[0-9.]+ ±|Mean +KLD" "$out.kld-quality-exact.log" 2>/dev/null || true; } | md5sum | cut -c1-12)
            b=$( { grep -hE "^ +[0-9]+ +[0-9.]+ ±|Mean +KLD" "$out.kld-quality-exact-replay.log" 2>/dev/null || true; } | md5sum | cut -c1-12)
            n=$( { grep -hE "^ +[0-9]+ +[0-9.]+ ±" "$out.kld-quality-exact.log" 2>/dev/null || true; } | wc -l)
            if [ "$n" -gt 0 ] && [ "$a" = "$b" ]; then echo "    quality-exact with and without the replay: the same KL divergence, chunk by chunk (as it must be)"
            elif [ "$n" -eq 0 ]; then echo "    quality-exact with and without the replay: no KL rows to compare"
            else echo "    quality-exact with and without the replay: DIFFERENT KL divergence: the replay changed the output"; fi
        else
            echo "    reference run failed, see $out.kld-ref.log"; tail -n 5 "$out.kld-ref.log" | sed 's/^/    /'
        fi
        rm -f "$kl_base"
    fi
    echo "# GPU governor at the end: $(fn_gov_status)"
    echo "# CPU governor at the end: $(fn_cpu_gov_info)"
    ;;
rev41 | rev411 | rev412 | rev413 | rev414 | rev415)
    # rev 41: NemoChonk-Nano only (FN_NEMOCHONK=FILE, first shard; ~2.5 h), with the USB copy when there is one.
    # The prompt room is the default now. Layer-major prompts (--moe-layer-major 1) take a prompt of up to 16384 tokens in
    # one pass over the experts and read the next layer while the current one computes.
    # Parts (FN_PARTS, default "speed long kv chat"; "kl" adds the fixed-text KL of q4_0 K/V):
    #   speed: smoke questions; balanced and quality with the new defaults, balanced without the room
    #   long:  ~9,500-token prompts at 32k and 64k (quality): the default (4096-token batches), layer-major, layer-major
    #          without its read-ahead; ~16,000-token prompts at 128k (balanced): the default and layer-major
    #   kv:    K/V and indexer keys in q4_0 against q8_0 at 128k, and 256k in q4_0 (all layer-major); K/V in a mapped file
    #          (mainline's --kv-offload-dir); a recall check: five codes out of a ~9,500-token list, q8_0 and q4_0
    #   chat:  a second turn after a ~9,500-token prompt with layer-major prompts
    # rev 41.1 (~50 min): the layer-major rows that ran out of memory in rev 41, now without read-ahead (the default).
    # Parts (FN_PARTS, default "long kv chat ahead"; "kl" as above):
    #   long:  layer-major at 32k, 64k and 128k; the default order at 64k for comparison
    #   kv:    q4_0 K/V at 128k and 256k, the recall check with q8_0 and q4_0
    #   chat:  a second turn with layer-major prompts
    #   ahead: the reworked read-ahead (1 GiB, still an experiment), last because it needs the most memory
    printf 'label\trun\tpp_tok_s\tpp_n\ttg_tok_s\ttg_n\n' > "$out"
    export GGML_SCHED_TIMING=128
    export FN_BENCH_RUNS=${FN_BENCH_RUNS:-3}
    echo "# GPU governor: $(fn_gov_status)"
    echo "# CPU governor: $(fn_cpu_gov_info)"
    trap 'restore_gov; on_exit' EXIT
    # rev 41.2 (~1 h with one Omko file, ~1 h 20 min with both): layer-major prompts are NemoChonk's default and the cache
    # may use all the memory that is free while decoding; Omko's smaller quants against UD-Q4_K_XL.
    # Parts (FN_PARTS, default "speed long omko kl"):
    #   speed: smoke; balanced and quality with the new defaults
    #   long:  64k (quality), 128k (balanced), 256k (balanced, q4_0 K/V)
    #   omko:  each Omko file found (FN_OMKO=FILE[:FILE], else *OM-IQ3_XXS*, *OM-IQ1_M* in the HF cache and ~/models): smoke,
    #          quality, quality with route bias 0.5, balanced, a ~9,500-token prompt at 64k
    #   kl:    KLD and top-1 of all of them against Q4 with the router's own experts, on the same text
    r411=0; [ "$mode" = rev411 ] && r411=1
    # rev 41.3 (~45 min): four options that need no new build, all with Omko's IQ3_XXS (FN_OMKO=FILE to choose the file).
    # Parts (FN_PARTS, default "quality balanced warm kl"):
    #   quality:  the default (4-8 experts at 80%, bias 0.5, read-ahead 2), read-ahead 3 and 4, 4-8 experts at 90%, 5-10 at
    #             90%, that with read-ahead 3, and the default once more (how far two equal rows are apart)
    #   balanced: the default (bias 1) and bias 0.5
    #   warm:     the first reply after a start, without and with the warm start, on subjects the hot list has not seen
    #   kl:       KLD, top-1 and fixed-text speed of all of them against Q4 with the router's own experts
    if [ "$mode" = rev412 ]; then parts=" ${FN_PARTS:-speed long omko kl} "
    elif [ "$mode" = rev413 ]; then parts=" ${FN_PARTS:-quality balanced warm kl} "
    # rev 41.4 (~45 min), Omko's IQ3_XXS again. Parts (FN_PARTS, default "mtp warm kl"):
    #   mtp:  MTP drafting with the head in Omko's file, in balanced and quality: off, 1 and 2 drafts, 2 drafts with routing and
    #         read-ahead for single tokens only (as before 41.4), 2 drafts with routing in the draft pass as well
    #   warm: the first reply after a cold start, after a 10 s pause with --moe-warm idle, and with a request at once
    #   kl:   KLD of single tokens and of batches of 3 (what checking 2 drafts computes), with the bigger cache of rev 41.4
    elif [ "$mode" = rev414 ]; then parts=" ${FN_PARTS:-mtp warm kl} "
    # rev 41.5 (~15 min), Omko's IQ3_XXS. Parts (FN_PARTS, default "start mtp"; "kl" as in rev 41.4):
    #   start: the first reply without a warm start and with the default (no flag given), after a 10 s pause
    #   mtp:   1 and 2 drafts in both presets: do they stay above the watchdog's limit now
    #   ops:   (not run by default) the GPU time per operation, for the time between the layers
    elif [ "$mode" = rev415 ]; then parts=" ${FN_PARTS:-start mtp} "
    elif [ $r411 = 1 ]; then parts=" ${FN_PARTS:-long kv chat ahead} "; else parts=" ${FN_PARTS:-speed long kv chat} "; fi
    part() { [[ $parts == *" $1 "* ]]; }
    nc=${FN_NEMOCHONK:-$(fn_find_model '*NemoChonk*Nano*-00001-of-*.gguf')}
    [ -n "$nc" ] || nc=$(fn_find_model '*NemoChonk*Nano*.gguf')
    [ -n "$nc" ] || { echo "# NemoChonk-Nano not found (FN_NEMOCHONK=/path/...-00001-of-00002.gguf)"; exit 1; }
    model=$nc
    echo "# NemoChonk: $nc"
    nc_usb=$(find_usb_copy)
    if [ -n "$nc_usb" ]; then
        echo "# copy on a USB drive: $nc_usb; every row reads it (--moe-mirror auto, as Studio does)"
        export LLAMA_ARG_MOE_MIRROR=auto
    else
        echo "# no copy on a USB drive (<drive>/models/<the shards>): every row reads the M.2 drive only"
    fi
    mode_line() {
        local f="$out.$1.log"
        [ -f "$f" ] || return 0
        echo "#   $1: $( { grep -h "flashnext: preset\|flashnext: nemochonk" "$f" || true; } | sed 's/.*flashnext: //' | cut -c1-160 | tr '\n' ' ')"
    }
    # the prompt room and the memory of each row: compute buffers reserved for prompts, the room measured after the first
    # prompt, the cache at the start, its largest and its last size, shrinks before prompts, the lowest MemAvailable
    room_summary() { # labels...
        python3 - "$out" "$@" <<'PY'
import re, sys, os
out, labels = sys.argv[1], sys.argv[2:]
rows = {}
for line in open(out, errors="replace"):
    f = line.rstrip("\n").split("\t")
    if len(f) >= 6 and f[1] in ("1", "2", "3"):
        try:
            rows.setdefault(f[0], []).append((float(f[2]), float(f[4])))
        except ValueError:
            pass
print("    %-26s %8s %8s %9s %9s %7s %18s %8s %8s %6s %14s" % ("row", "ms/tok", "prompt/s", "compute", "room", "cache", "start/max/end", "pp shr", "lowest", "CPU sp", "resize/moved"))
for l in labels:
    p = f"{out}.{l}.log"
    if not os.path.exists(p):
        continue
    t = open(p, errors="replace").read()
    r = rows.get(l)
    tg = 1000.0/(sum(x[1] for x in r)/len(r)) if r and all(x[1] > 0 for x in r) else 0
    pp = sum(x[0] for x in r)/len(r) if r else 0
    # GPU and host compute buffers of the last reserve (both are system memory on the board)
    cg = re.findall(r"sched_reserve:\s+Vulkan0 compute buffer size =\s+([\d.]+) MiB", t)
    ch = re.findall(r"sched_reserve:\s+Vulkan_Host compute buffer size =\s+([\d.]+) MiB", t)
    comp = [str(float(cg[-1]) + (float(ch[-1]) if ch else 0))] if cg else []
    room = re.findall(r"flashnext prompt room: (\d+) MiB, (\d+) shrinks", t)
    if not room:  # rev 40.1: the room is known at the start, the exit line may be missing (a killed row)
        room = [(x, "?") for x in re.findall(r"flashnext prompt room: prompts need (\d+) MiB", t)]
    start = re.findall(r"flashnext elastic cache: (\d+) MiB committed", t)
    summ = re.findall(r"flashnext elastic cache: (\d+) shrinks, (\d+) grows, now (\d+) MiB, smallest (\d+) MiB of up to (\d+) MiB, lowest MemAvailable seen (-?\d+) MiB", t)
    grown = [int(x) for x in re.findall(r"flashnext elastic cache: [^\n]*?-> (\d+) MiB", t)]
    s = summ[-1] if summ else None
    rz = re.findall(r"flashnext elastic cache: (\d+) ms resizing, (\d+) experts moved", t)
    mg = re.findall(r"prompt margin (\d+) MiB", t)
    st = start[0] if start else "?"
    mx = max(grown + [int(st)]) if st != "?" else "?"
    print("    %-26s %8.1f %8.1f %9s %9s %7s %18s %8s %8s %6s %14s" % (l, tg, pp, ("%.0f MiB" % float(comp[0])) if comp else "-",
          (room[-1][0] + " MiB") if room else "off", (s[4] if s else "-"), "%s/%s/%s" % (st, mx, s[2] if s else "?"),
          room[-1][1] if room else "-", (s[5] + " MiB") if s else "-",
          # decode splits on the CPU (1 = the input embeddings; rev 40's room rows had 29: the experts ran on the CPU)
          (re.findall(r"\(decode\), per graph [\d.]+ ms in compute_splits: [\d.]+ GPU \+ ([\d.]+) CPU splits", t) or ["-"])[-1],
          ("%s ms/%s" % rz[-1]) + ((" m%s" % mg[-1]) if mg else "") if rz else "-"))
PY
    }
    # layer-major prompts: what each did (tokens, seconds, reads) and the context the server really used
    lm_lines() { # labels...
        local l
        for l in "$@"; do
            { grep -h "decode_layer_major: flashnext" "$out.$l.log" || true; } | sed "s/.*layer-major: /#   $l: /" | cut -c1-260
        done
    }
    # five codes out of a long list, one question: the indexer has to find the rows and the K/V to be precise enough
    needle_run() { # label, server args...
        local label=$1; shift
        echo "# $label: $(fn_wait_mem) MiB available before start"
        while curl -s "localhost:$port/health" > /dev/null 2>&1; do port=$((port + 1)); done
        "$here/llama-server" -m "$model" --port "$port" --no-webui -np 1 -lv 4 "$@" > "$out.$label.log" 2>&1 &
        local pid=$! ok=0
        server_pid=$pid
        for _ in $(seq 1 900); do
            curl -s "localhost:$port/health" 2>/dev/null | grep -q ok && { ok=1; break; }
            kill -0 $pid 2>/dev/null || break
            sleep 1
        done
        if [ $ok = 1 ]; then
            python3 - "$port" "$label" "${FN_NEEDLE_LINES:-480}" "${FN_REQ_TIMEOUT_S:-900}" <<'PY' || true
import json, random, sys, urllib.request
port, label, n, tmo = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
random.seed(11)
kinds = ["pump", "valve", "motor", "relay", "sensor", "heater", "inverter", "gearbox", "filter", "fan"]
rows = [(f"{random.choice(kinds)} {i}", str(random.randint(100000, 999999))) for i in range(1, n + 1)]
text = "\n".join(f"The access code of {a} in building {random.randint(1, 40)} is {c}." for a, c in rows)
ask = [rows[int(n*f)] for f in (0.04, 0.27, 0.5, 0.73, 0.96)]
q = text + "\n\nWhat are the access codes of " + ", ".join(a for a, _ in ask) + "? Answer with the five codes only, in that order."
req = {"messages": [{"role": "user", "content": q}], "max_tokens": 512, "temperature": 0, "chat_template_kwargs": {"reasoning_effort": "low"}}
try:
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://localhost:{port}/v1/chat/completions",
        json.dumps(req).encode(), {"Content-Type": "application/json"}), timeout=tmo))
    t = r["timings"]; m = r["choices"][0]["message"]
    a = (m.get("content") or "").strip()
    print("#   %s: %d/5 codes right, %d prompt tokens at %.1f tok/s, %d tokens at %.2f tok/s: %s" % (label,
        sum(c in a for _, c in ask), t["prompt_n"], t["prompt_per_second"], t["predicted_n"], t["predicted_per_second"], a.replace("\n", " ")[:80]))
except Exception as e:
    print("#   %s: FAILED %s" % (label, e))
PY
        else
            echo "#   $label: the server did not start: $(tail -n 2 "$out.$label.log" | tr '\n' ' ' | cut -c1-200)"
        fi
        stop_pid $pid || true
        server_pid=
        gov_unpin
    }
    lm=(--nvme-mode on --moe-layer-major 1)
    if [ "$mode" = rev414 ] || [ "$mode" = rev415 ]; then
        q4_model=$nc
        export FLASHNEXT_HOT_LIST="$out.hot" # the list your server uses stays as it is
        om=${FN_OMKO:-$(fn_find_model '*NemoChonk*Nano*OM-IQ3_XXS*.gguf')}
        [ -n "$om" ] && [ -f "$om" ] || { echo "# Omko's IQ3_XXS not found${om:+: $om} (FN_OMKO=/path/to/the/file.gguf)"; exit 1; }
        model=$om
        u=$(find_usb_copy)
        echo "# Omko: $om ($(( $(stat -L -c %s "$om") / 1000000 )) MB)${u:+, copy on the USB drive}"
        [ -n "$u" ] && export LLAMA_ARG_MOE_MIRROR=auto
        b=(--nvme-mode on --moe-preset balanced)
        q=(--nvme-mode on --moe-preset quality --moe-route-bias 0.5)
        d1=(--nvme-spec --spec-type draft-mtp --spec-draft-n-max 1)
        d2=(--nvme-spec --spec-type draft-mtp --spec-draft-n-max 2)
        rows=(); klr=()
        if [ "$mode" = rev415 ]; then
            if part start; then
                rm -f "$out.hot"
                server_run "bal" "${b[@]}" # writes the hot list, from the technical statements
                rows+=(bal)
                if [ -s "$out.hot" ]; then
                    cp "$out.hot" "$out.warm.hot"
                    # not counted: these short prompts need shaders the row before did not
                    FN_BENCH_RUNS=1 FN_PROMPT_SET=mixed FLASHNEXT_HOT_LIST="$out.cold.hot" server_run "om3-prime" "${b[@]}" --moe-warm save
                    FN_IDLE_S=10 FN_PROMPT_SET=mixed FLASHNEXT_HOT_LIST="$out.cold.hot" server_run "om3-cold1" "${b[@]}" --moe-warm save
                    cp "$out.warm.hot" "$out.use.hot"
                    FN_IDLE_S=10 FN_PROMPT_SET=mixed FLASHNEXT_HOT_LIST="$out.use.hot" server_run "om3-idle1" "${b[@]}"
                    rm -f "$out.cold.hot" "$out.use.hot" "$out.warm.hot"
                    rows+=(om3-cold1 om3-idle1)
                else
                    echo "# warm start: the first row wrote no hot list, rows skipped"
                fi
            fi
            if part mtp; then
                server_run "bal-mtp1"  "${b[@]}" "${d1[@]}"
                server_run "bal-mtp2"  "${b[@]}" "${d2[@]}"
                server_run "qual-mtp1" "${q[@]}" "${d1[@]}"
                server_run "qual-mtp2" "${q[@]}" "${d2[@]}"
                rows+=(bal-mtp1 bal-mtp2 qual-mtp1 qual-mtp2)
            fi
            if part ops; then
                GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_SHAPES=1 GGML_VK_PERF_LOGGER_FREQUENCY=1000000000 server_run "bal-ops" "${b[@]}"
                awk '/^Vulkan Timings:/{blk=""} {blk=blk $0 "\n"} END{printf "%s", blk}' "$out.bal-ops.log" > "$out.bal-ops.txt" || true
                echo "# bal-ops: GPU time per operation over the whole run, prompts included, is in $(basename "$out").bal-ops.txt"
            fi
        fi
        if [ "$mode" = rev414 ] && part mtp; then
            server_run "bal"           "${b[@]}"
            server_run "bal-mtp1"      "${b[@]}" "${d1[@]}"
            server_run "bal-mtp2"      "${b[@]}" "${d2[@]}"
            server_run "bal-mtp2-old"  "${b[@]}" "${d2[@]}" --moe-spec-tokens 1
            server_run "bal-mtp2-db1"  "${b[@]}" "${d2[@]}" --moe-route-bias-mtp 1
            server_run "qual"          "${q[@]}"
            server_run "qual-mtp1"     "${q[@]}" "${d1[@]}"
            server_run "qual-mtp2"     "${q[@]}" "${d2[@]}"
            server_run "bal-again"     "${b[@]}"
            rows+=(bal bal-again bal-mtp1 bal-mtp2 bal-mtp2-old bal-mtp2-db1 qual qual-mtp1 qual-mtp2)
        fi
        if part warm; then
            rm -f "$out.hot"
            server_run "om3-list" "${b[@]}" # writes the hot list, from the technical statements
            if [ -s "$out.hot" ]; then
                cp "$out.hot" "$out.warm.hot"
                # not counted: these short prompts need shaders the rows before did not
                FN_BENCH_RUNS=1 FN_PROMPT_SET=mixed FLASHNEXT_HOT_LIST="$out.cold.hot" server_run "om3-prime" "${b[@]}" --moe-warm save
                for i in 1 2; do
                    FN_IDLE_S=10 FN_PROMPT_SET=mixed FLASHNEXT_HOT_LIST="$out.cold.hot" server_run "om3-cold$i" "${b[@]}" --moe-warm save
                    cp "$out.warm.hot" "$out.use.hot"
                    FN_IDLE_S=10 FN_PROMPT_SET=mixed FLASHNEXT_HOT_LIST="$out.use.hot" server_run "om3-idle$i" "${b[@]}" --moe-warm idle
                done
                cp "$out.warm.hot" "$out.use.hot"
                FN_PROMPT_SET=mixed FLASHNEXT_HOT_LIST="$out.use.hot" server_run "om3-idle-now" "${b[@]}" --moe-warm idle
                rm -f "$out.cold.hot" "$out.use.hot" "$out.warm.hot"
                rows+=(om3-cold1 om3-idle1 om3-cold2 om3-idle2 om3-idle-now)
            else
                echo "# warm start: om3-list wrote no hot list, rows skipped"
            fi
        fi
        if part kl && [ -x "$here/llama-perplexity" ]; then
            echo "# KLD against Q4 with the router's own experts, ${FN_KLD_CHUNKS:-2} x 512 tokens, the same text for every row"
            kl_base="$out.kld-nc-ref.bin"
            ncr=FLASHNEXT_HOST_RESERVE_MIB=${FN_NC_KLD_RESERVE_MIB:-768}
            model=$q4_model
            kld_run nc-ref "$ncr" FLASHNEXT_NC_EXACT=1 --moe-preset quality-exact -b 512 --kl-divergence-base "$kl_base"
            model=$om
            if [ -s "$kl_base" ]; then
                kv=(-b 512 --kl-divergence-base "$kl_base" --kl-divergence)
                t3=(--nvme-ubatch 3 --moe-spec-tokens 3)
                kld_run bal        "$ncr" --moe-preset balanced "${kv[@]}"
                kld_run bal-mtp2   "$ncr" --moe-preset balanced "${t3[@]}" "${kv[@]}"
                kld_run qual       "$ncr" --moe-preset quality --moe-route-bias 0.5 "${kv[@]}"
                kld_run qual-mtp2  "$ncr" --moe-preset quality --moe-route-bias 0.5 "${t3[@]}" "${kv[@]}"
                klr=(bal bal-mtp2 qual qual-mtp2)
                kld_table "${klr[@]}" || true
            else
                echo "#   the reference run failed, no KLD:"; tail -n 4 "$out.kld-nc-ref.log" | cut -c1-240 | sed 's/^/#     /' || true
            fi
            rm -f "$kl_base"
        fi
        if [ ${#rows[@]} -gt 0 ]; then
            for l in "${rows[@]}"; do mode_line "$l"; done
            if [ "$mode" = rev415 ]; then
                echo "# summary (rev 41.4 board: balanced 28.0-28.4 tok/s, 1 draft 22.4, quality 20.7; 2 drafts in balanced"
                echo "#   (all 3 rows) and 1 draft in quality were killed at 630-647 MiB available)"
            else
                echo "# summary (rev 41.3 board: balanced 28.7 tok/s, quality 18.1-20.6)"
            fi
            rev32_summary "${rows[@]}" || true
            room_summary "${rows[@]}" || true
        fi
        python3 - "$out" <<'PY' || true
import os, re, sys
out = sys.argv[1]
sp, dr = {}, {}
for line in open(out, errors="replace"):
    f = line.rstrip("\n").split("\t")
    if len(f) >= 6 and f[1] in ("1", "2", "3"):
        try:
            sp.setdefault(f[0], []).append(float(f[4]))
            m = re.match(r"draft (\d+)/(\d+)", f[6]) if len(f) > 6 else None
            if m: dr.setdefault(f[0], []).append((int(m[1]), int(m[2]), int(f[5])))
        except ValueError: pass
def read(p):
    return open(p, errors="replace").read() if os.path.exists(p) else ""
def last(rx, t):
    m = re.findall(rx, t)
    return m[-1] if m else None
what = {"bal": "balanced, no drafts", "bal-again": "the same once more", "bal-mtp1": "1 draft", "bal-mtp2": "2 drafts",
        "bal-mtp2-old": "2, routing for single tokens only", "bal-mtp2-db1": "2, routing in the draft pass too",
        "qual": "quality, no drafts", "qual-mtp1": "1 draft", "qual-mtp2": "2 drafts"}
got = [n for n in what if n in sp or os.path.exists(f"{out}.kld-{n}.log")]
if got:
    print("# MTP drafting (tok/s: mean of the replies after the first; a step = drafting and checking, whole run with the first reply;")
    print("#   KLD of the -mtp2 rows: batches of 3 tokens, as when 2 drafts are checked)")
    print("    %-14s %-34s %7s %9s %11s %9s %22s %7s %7s" % ("row", "what", "tok/s", "accepted", "tokens/step", "ms/step", "disk + GPU + layers + rest", "KLD", "top-1"))
    for n in got:
        t, k = read(f"{out}.{n}.log"), read(f"{out}.kld-{n}.log")
        d = last(r"decode per token: ([\d.]+) ms = expert I/O ([\d.]+) \+ waiting for the GPU ([\d.]+) \+ between layers ([\d.]+) \+ between tokens ([\d.]+)", t)
        a = dr.get(n); v = sp.get(n)
        acc = "%.0f%%" % (100*sum(x[0] for x in a)/max(1, sum(x[1] for x in a))) if a else "-"
        tps = "%.2f" % (sum(x[2] for x in a)/max(1, sum(x[2] - x[0] for x in a))) if a else "1.00"
        kl, top = last(r"Mean\s+KLD:\s+([-\d.]+)", k), last(r"Same top p:\s+([\d.]+)", k)
        print("    %-14s %-34s %7s %9s %11s %9s %22s %7s %7s" % (n, what[n], "%.1f" % (sum(v)/len(v)) if v else "-", acc, tps if v else "-",
              d[0] if d else "-", " + ".join(d[1:]) if d else "-", "%.3f" % float(kl) if kl else "-", "%.1f%%" % float(top) if top else "-"))
wr = [n for n in ("om3-cold1", "om3-idle1", "om3-cold2", "om3-idle2", "om3-idle-now") if os.path.exists(f"{out}.{n}.log")]
if wr:
    print("# the first reply after a start (balanced; requests on other subjects than the hot list's; 10 s pause but for idle-now)")
    print("    %-14s %-28s %9s %15s %14s %12s" % ("row", "read while idle", "prompt", "first reply", "both together", "later tok/s"))
    tot = {}
    for n in wr:
        t = read(f"{out}.{n}.log")
        pe = re.search(r"prompt eval time =\s+([\d.]+) ms", t)
        ev = re.search(r"(?<!prompt )eval time =\s+([\d.]+) ms /\s+\d+ tokens \(\s*[\d.]+ ms per token,\s*([\d.]+) tokens per second", t)
        w = re.findall(r"warm start: \d+ experts \((\d+) MiB\) read while idle in ([\d.]+) s", t)
        v = sp.get(n)
        if not (pe and ev):
            print("    %-14s failed" % n); continue
        both = (float(pe[1]) + float(ev[1]))/1e3
        tot.setdefault(n[4:8], []).append((both, float(ev[2])))
        print("    %-14s %-28s %7.1f s %9.1f tok/s %12.1f s %12s" % (n, ", ".join("%s MiB in %s s" % x for x in w[:2]) or "-",
              float(pe[1])/1e3, float(ev[2]), both, "%.1f" % (sum(v)/len(v)) if v else "-"))
PY
        rm -f "$out.hot"
    elif [ "$mode" = rev413 ]; then
        q4_model=$nc
        # the test keeps its own hot list, so the one your server uses stays as it is
        export FLASHNEXT_HOT_LIST="$out.hot"
        om=${FN_OMKO:-$(fn_find_model '*NemoChonk*Nano*OM-IQ3_XXS*.gguf')}
        [ -n "$om" ] && [ -f "$om" ] || { echo "# Omko's IQ3_XXS not found${om:+: $om} (FN_OMKO=/path/to/the/file.gguf)"; exit 1; }
        model=$om
        u=$(find_usb_copy)
        echo "# Omko: $om ($(( $(stat -L -c %s "$om") / 1000000 )) MB)${u:+, copy on the USB drive}"
        [ -n "$u" ] && export LLAMA_ARG_MOE_MIRROR=auto
        [ -n "$u" ] || echo "#   no copy of it in <USB drive>/models: every row reads the M.2 drive only, slower than in the rev 41.2 run"
        q=(--nvme-mode on --moe-preset quality --moe-route-bias 0.5)
        b=(--nvme-mode on --moe-preset balanced)
        ra3=(--moe-read-ahead 3); ra4=(--moe-read-ahead 4)
        m90=(--moe-dynamic-k 4:8:0.9); k10=(--moe-dynamic-k 5:10:0.9)
        rows=(); klr=()
        if part quality; then
            server_run "om3-quality"         "${q[@]}"
            server_run "om3-quality-ra3"     "${q[@]}" "${ra3[@]}"
            server_run "om3-quality-ra4"     "${q[@]}" "${ra4[@]}"
            server_run "om3-quality-m90"     "${q[@]}" "${m90[@]}"
            server_run "om3-quality-k10"     "${q[@]}" "${k10[@]}"
            server_run "om3-quality-k10-ra3" "${q[@]}" "${k10[@]}" "${ra3[@]}"
            server_run "om3-quality-again"   "${q[@]}"
            rows+=(om3-quality om3-quality-ra3 om3-quality-ra4 om3-quality-m90 om3-quality-k10 om3-quality-k10-ra3 om3-quality-again)
        fi
        if part balanced || part warm; then # the warm rows need the hot list this one writes
            rm -f "$out.hot"
            server_run "om3-balanced" "${b[@]}"
            rows+=(om3-balanced)
            [ -s "$out.hot" ] && cp "$out.hot" "$out.warm.hot"
        fi
        if part balanced; then
            server_run "om3-balanced-b05" "${b[@]}" --moe-route-bias 0.5
            rows+=(om3-balanced-b05)
        fi
        if part warm; then
            if [ -s "$out.warm.hot" ]; then
                # not counted: these short prompts need shaders the rows before did not, the first start would pay for them
                FN_BENCH_RUNS=1 FN_PROMPT_SET=mixed FLASHNEXT_HOT_LIST="$out.cold.hot" server_run "om3-prime" "${b[@]}" --moe-warm save
                # a cold and a warm start in turn, twice; every warm start reads the same list, whatever the rows before wrote
                for i in 1 2; do
                    FN_PROMPT_SET=mixed FLASHNEXT_HOT_LIST="$out.cold.hot" server_run "om3-cold$i" "${b[@]}" --moe-warm save
                    cp "$out.warm.hot" "$out.use.hot"
                    FN_PROMPT_SET=mixed FLASHNEXT_HOT_LIST="$out.use.hot"  server_run "om3-warm$i" "${b[@]}" --moe-warm on
                done
                rm -f "$out.cold.hot" "$out.use.hot"
                rows+=(om3-cold1 om3-warm1 om3-cold2 om3-warm2)
            else
                echo "# warm start: om3-balanced wrote no hot list, rows skipped"
            fi
        fi
        if part kl && [ -x "$here/llama-perplexity" ]; then
            echo "# KLD against Q4 with the router's own experts, ${FN_KLD_CHUNKS:-2} x 512 tokens one at a time, the same text for every row"
            kl_base="$out.kld-nc-ref.bin"
            ncr=FLASHNEXT_HOST_RESERVE_MIB=${FN_NC_KLD_RESERVE_MIB:-768}
            model=$q4_model
            kld_run nc-ref "$ncr" FLASHNEXT_NC_EXACT=1 --moe-preset quality-exact -b 512 --kl-divergence-base "$kl_base"
            model=$om
            if [ -s "$kl_base" ]; then
                kv=(-b 512 --kl-divergence-base "$kl_base" --kl-divergence)
                kq=(--moe-preset quality --moe-route-bias 0.5)
                if part quality; then
                    kld_run om3-quality         "$ncr" "${kq[@]}" "${kv[@]}"
                    kld_run om3-quality-ra3     "$ncr" "${kq[@]}" "${ra3[@]}" "${kv[@]}"
                    kld_run om3-quality-ra4     "$ncr" "${kq[@]}" "${ra4[@]}" "${kv[@]}"
                    kld_run om3-quality-m90     "$ncr" "${kq[@]}" "${m90[@]}" "${kv[@]}"
                    kld_run om3-quality-k10     "$ncr" "${kq[@]}" "${k10[@]}" "${kv[@]}"
                    kld_run om3-quality-k10-ra3 "$ncr" "${kq[@]}" "${k10[@]}" "${ra3[@]}" "${kv[@]}"
                    kld_run om3-quality-again   "$ncr" "${kq[@]}" "${kv[@]}"
                    klr+=(om3-quality om3-quality-ra3 om3-quality-ra4 om3-quality-m90 om3-quality-k10 om3-quality-k10-ra3 om3-quality-again)
                fi
                if part balanced; then
                    kld_run om3-balanced        "$ncr" --moe-preset balanced "${kv[@]}"
                    kld_run om3-balanced-b05    "$ncr" --moe-preset balanced --moe-route-bias 0.5 "${kv[@]}"
                    klr+=(om3-balanced om3-balanced-b05)
                fi
                if [ ${#klr[@]} -gt 0 ]; then
                    kld_table "${klr[@]}" || true
                    kld_speed nc-ref "${klr[@]}"
                fi
            else
                echo "#   the reference run failed, no KLD:"; tail -n 4 "$out.kld-nc-ref.log" | cut -c1-240 | sed 's/^/#     /' || true
            fi
            rm -f "$kl_base"
        fi
        if [ ${#rows[@]} -gt 0 ]; then
            for l in "${rows[@]}"; do mode_line "$l"; done
            echo "# summary (rev 41.2 board: quality with bias 0.5 49.9 ms a token, balanced 34.1)"
            rev32_summary "${rows[@]}" || true
            room_summary "${rows[@]}" || true
        fi
        # the four options in two tables: quality against speed, and the first reply after a start
        python3 - "$out" <<'PY' || true
import os, re, sys
out = sys.argv[1]
sp = {}
for line in open(out, errors="replace"):
    f = line.rstrip("\n").split("\t")
    if len(f) >= 6 and f[1] in ("1", "2", "3"):
        try: sp.setdefault(f[0], []).append(float(f[4]))
        except ValueError: pass
def read(p):
    return open(p, errors="replace").read() if os.path.exists(p) else ""
def last(rx, t):
    m = re.findall(rx, t)
    return m[-1] if m else None
names = ["om3-quality", "om3-quality-again", "om3-quality-ra3", "om3-quality-ra4", "om3-quality-m90", "om3-quality-k10",
         "om3-quality-k10-ra3", "om3-balanced", "om3-balanced-b05"]
what = {"om3-quality": "default: 4-8 at 80%, read-ahead 2", "om3-quality-again": "the same once more", "om3-quality-ra3": "read-ahead 3",
        "om3-quality-ra4": "read-ahead 4", "om3-quality-m90": "4-8 experts at 90%", "om3-quality-k10": "5-10 experts at 90%",
        "om3-quality-k10-ra3": "5-10 at 90%, read-ahead 3", "om3-balanced": "default: 3-6 at 60%, bias 1", "om3-balanced-b05": "bias 0.5"}
got = [n for n in names if n in sp or os.path.exists(f"{out}.kld-{n}.log")]
if got:
    print("# quality against speed (tok/s: mean of the replies after the first, their text differs from row to row;")
    print("#   fixed ms: the KLD text, the same for every row, so the better speed comparison, with a small cache)")
    print("    %-20s %-34s %8s %7s %8s %9s %6s %7s %7s" % ("row", "what", "KLD", "top-1", "tok/s", "fixed ms", "hits", "subst.", "ahead"))
    for n in got:
        t = read(f"{out}.kld-{n}.log")
        k = last(r"Mean\s+KLD:\s+([-\d.]+)", t); top = last(r"Same top p:\s+([\d.]+)", t)
        ms = last(r"flashnext decode per token: ([\d.]+) ms", t); hit = last(r"ubatch <= 8: .*hit rate = ([\d.]+)%", t)
        sub = last(r"flashnext route: \d+ of \d+ kept experts \(([\d.]+)%\)", t)
        ah = last(r"of \d+ decode misses \(([\d.]+)%\) came from the read-ahead", t)
        v = sp.get(n)
        print("    %-20s %-34s %8s %7s %8s %9s %6s %7s %7s" % (n, what[n], "%.3f" % float(k) if k else "-", "%.1f%%" % float(top) if top else "-",
              "%.1f" % (sum(v)/len(v)) if v else "-", ms or "-", (hit + "%") if hit else "-", (sub + "%") if sub else "-", (ah + "%") if ah else "-"))
def secs(ts):  # "1.16.678.539": minutes, seconds, ms, us
    a = [int(x) for x in ts.split(".")]
    return a[0]*60 + a[1] + a[2]/1e3
wr = [n for n in ("om3-cold1", "om3-warm1", "om3-cold2", "om3-warm2") if os.path.exists(f"{out}.{n}.log")]
if wr:
    print("# the first reply after a start (balanced; requests on other subjects than the hot list's)")
    print("    %-12s %8s %16s %12s %12s %14s %12s" % ("row", "ready", "loaded", "prompt", "first reply", "until it ends", "later tok/s"))
    tot = {}
    for n in wr:
        t = read(f"{out}.{n}.log")
        r = re.search(r"^([\d.]+) I .*all slots are idle", t, re.M)
        pe = re.search(r"prompt eval time =\s+([\d.]+) ms", t); ev = re.search(r"(?<!prompt )eval time =\s+([\d.]+) ms /\s+\d+ tokens \(\s*[\d.]+ ms per token,\s*([\d.]+) tokens per second", t)
        w = re.search(r"warm start: \d+ experts \((\d+) MiB\).*?loaded in ([\d.]+) s", t)
        v = sp.get(n)
        if not (r and pe and ev):
            print("    %-12s failed" % n); continue
        ready = secs(r.group(1)); end = ready + (float(pe.group(1)) + float(ev.group(1)))/1e3
        tot.setdefault(n[4:8], []).append((end, float(ev.group(2))))
        print("    %-12s %6.1f s %16s %10.1f s %6.1f tok/s %12.1f s %12s" % (n, ready, ("%s MiB, %s s" % w.groups()) if w else "-",
              float(pe.group(1))/1e3, float(ev.group(2)), end, "%.1f" % (sum(v)/len(v)) if v else "-"))
    if "cold" in tot and "warm" in tot:
        m = lambda k, i: sum(x[i] for x in tot[k])/len(tot[k])
        print("    first reply %.1f -> %.1f tok/s; from the start of the server to the end of the first reply %.1f -> %.1f s" % (
            m("cold", 1), m("warm", 1), m("cold", 0), m("warm", 0)))
PY
        rm -f "$out.hot" "$out.warm.hot"
    elif [ "$mode" = rev412 ]; then
        q4_model=$nc
        long_run() { FN_BENCH_RUNS=${FN_LONG_RUNS:-2} FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-760} n_gen=64 server_run "$@"; }
        k128_run() { FN_BENCH_RUNS=${FN_LONG_RUNS:-2} FN_REQ_TIMEOUT_S=${FN_128K_TIMEOUT_S:-1800} \
                     FN_PROMPT_SENTENCES=${FN_128K_SENTENCES:-1300} n_gen=64 server_run "$@"; }
        b05=(--moe-route-bias 0.5)
        rows=(); klr=()
        # Omko's files: label prefix om3 / om1
        om_files=(); om_tags=()
        if [ -n "${FN_OMKO:-}" ]; then
            IFS=: read -r -a om_files <<< "$FN_OMKO"
        else
            for q in IQ3_XXS IQ1_M; do
                f=$(fn_find_model "*NemoChonk*Nano*OM-$q*.gguf")
                [ -n "$f" ] && om_files+=("$f")
            done
        fi
        om_no_usb=0
        for f in "${om_files[@]}"; do
            [ -f "$f" ] || { echo "# FN_OMKO: no such file: $f"; exit 1; }
            case "$f" in *IQ3_XXS*) t=om3 ;; *IQ1_M*) t=om1 ;; *) t=om$(( ${#om_tags[@]} + 1 ))x ;; esac
            om_tags+=("$t")
            model=$f; u=$(find_usb_copy); model=$q4_model
            echo "# $t: $f ($(( $(stat -L -c %s "$f") / 1000000 )) MB)${u:+, copy on the USB drive}"
            if [ -z "$u" ] && [ -n "$nc_usb" ]; then
                om_no_usb=1
                echo "#   no copy of it in <USB drive>/models, so Q4 is also measured without its copy (the -nousb rows): compare with those"
            fi
        done
        if [ ${#om_files[@]} = 0 ] && { part omko || part kl; }; then
            echo "# no Omko file found, its rows are skipped. To get them (41.4 and 25.4 GB):"
            echo "#   hf download omko-ai/NemoChonk-Nano-95B-A7B-Preview-llama_cpp-GGUF NemoChonk-Nano-95B-A7B-Preview-llama_cpp-OM-IQ3_XXS-41.4GB.gguf"
            echo "#   hf download omko-ai/NemoChonk-Nano-95B-A7B-Preview-llama_cpp-GGUF NemoChonk-Nano-95B-A7B-Preview-llama_cpp-OM-IQ1_M-25.4GB.gguf"
        fi
        if part speed; then
            smoke_run "nc-smoke" --nvme-mode on
            server_run "nc-balanced" --nvme-mode on --moe-preset balanced
            server_run "nc-quality"  --nvme-mode on --moe-preset quality
            rows+=(nc-balanced nc-quality)
        fi
        if part long; then
            long_run "nc-64k"   --nvme-mode on --moe-preset quality -c 65536
            k128_run "nc-128k"  --nvme-mode on --moe-preset balanced -c 131072
            k128_run "nc-256k"  --nvme-mode on --moe-preset balanced -c 262144 -ctk q4_0 -ctv q4_0
            rows+=(nc-64k nc-128k nc-256k)
        fi
        if part omko && [ ${#om_files[@]} -gt 0 ]; then
            if [ $om_no_usb = 1 ]; then
                server_run "nc-balanced-nousb" --nvme-mode on --moe-preset balanced --moe-mirror off
                server_run "nc-quality-nousb"  --nvme-mode on --moe-preset quality --moe-mirror off
                rows+=(nc-balanced-nousb nc-quality-nousb)
            fi
            for i in "${!om_files[@]}"; do
                model=${om_files[$i]}; t=${om_tags[$i]}
                smoke_run "$t-smoke"       --nvme-mode on
                server_run "$t-quality"     --nvme-mode on --moe-preset quality --moe-route-bias 1 # rev 41.3: 0.5 is the default for ~3 bits
                server_run "$t-quality-b05" --nvme-mode on --moe-preset quality "${b05[@]}"
                server_run "$t-balanced"    --nvme-mode on --moe-preset balanced
                long_run   "$t-64k"         --nvme-mode on --moe-preset quality -c 65536
                rows+=("$t-quality" "$t-quality-b05" "$t-balanced" "$t-64k")
            done
            model=$q4_model
        fi
        if part kl && [ -x "$here/llama-perplexity" ]; then
            echo "# KLD against Q4 with the router's own experts, 2 x 512 tokens one at a time, the same text for every file"
            kl_base="$out.kld-nc-ref.bin"
            ncr=FLASHNEXT_HOST_RESERVE_MIB=${FN_NC_KLD_RESERVE_MIB:-768}
            kld_run nc-ref "$ncr" FLASHNEXT_NC_EXACT=1 --moe-preset quality-exact -b 512 --kl-divergence-base "$kl_base"
            if [ -s "$kl_base" ]; then
                kv=(-b 512 --kl-divergence-base "$kl_base" --kl-divergence)
                kld_run nc-quality  "$ncr" --moe-preset quality  "${kv[@]}"
                kld_run nc-balanced "$ncr" --moe-preset balanced "${kv[@]}"
                klr+=(nc-quality nc-balanced)
                for i in "${!om_files[@]}"; do
                    model=${om_files[$i]}; t=${om_tags[$i]}
                    kld_run "$t-exact"       "$ncr" FLASHNEXT_NC_EXACT=1 --moe-preset quality-exact "${kv[@]}"
                    kld_run "$t-quality"     "$ncr" --moe-preset quality --moe-route-bias 1 "${kv[@]}"
                    kld_run "$t-quality-b05" "$ncr" --moe-preset quality "${b05[@]}" "${kv[@]}"
                    kld_run "$t-balanced"    "$ncr" --moe-preset balanced "${kv[@]}"
                    klr+=("$t-exact" "$t-quality" "$t-quality-b05" "$t-balanced")
                done
                model=$q4_model
                echo "    (rev 39/40 board: quality 0.073, balanced 0.193-0.201; estimates: om3 quality ~0.09, om3 quality-b05 ~0.07)"
                kld_table "${klr[@]}" || true
                kld_speed nc-ref "${klr[@]}"
            fi
            rm -f "$kl_base"
        fi
        if [ ${#rows[@]} -gt 0 ]; then
            for l in "${rows[@]}"; do mode_line "$l"; done
            lm_lines "${rows[@]}"
            echo "# summary (before: rev 41 balanced 46.3 ms, quality 62.1; rev 41.1 64k 91.5 ms, cache 6000; 128k 62.0, 5930; 256k 65.7, 4622)"
            rev32_summary "${rows[@]}" || true
            room_summary "${rows[@]}" || true
        fi
        # one line per file and preset: how close, how fast
        python3 - "$out" <<'PY' || true
import re, sys, os, glob
out = sys.argv[1]
sp = {}
for line in open(out, errors="replace"):
    f = line.rstrip("\n").split("\t")
    if len(f) >= 6 and f[1] in ("1", "2", "3"):
        try: sp.setdefault(f[0], []).append(float(f[4]))
        except ValueError: pass
kl = {}
for p in glob.glob(out + ".kld-*.log"):
    t = open(p, errors="replace").read()
    a = re.findall(r"Mean\s+KLD:\s+([-\d.]+)", t); b = re.findall(r"Same top p:\s+([\d.]+)", t)
    if a: kl[p.rsplit(".kld-", 1)[1][:-4]] = (float(a[-1]), float(b[-1]) if b else 0.0)
names = [n for n in dict.fromkeys(list(sp) + list(kl)) if re.search(r"-(balanced|quality|exact)", n)]
if kl and names:
    print("# quality against speed (nc = UD-Q4_K_XL, om3 = Omko IQ3_XXS, om1 = Omko IQ1_M)")
    print("    %-22s %8s %7s %8s" % ("row", "KLD", "top-1", "tok/s"))
    for n in names:
        k = kl.get(n) or kl.get(n.replace("-nousb", ""))
        v = sp.get(n)
        print("    %-22s %8s %7s %8s" % (n, "%.3f" % k[0] if k else "-", "%.1f%%" % k[1] if k else "-", "%.1f" % (sum(v)/len(v)) if v else "-"))
PY
    elif [ $r411 = 1 ]; then
        s128=${FN_128K_SENTENCES:-1300}
        lr=${FN_LONG_RUNS:-2}
        q4=(-ctk q4_0 -ctv q4_0)
        long_run() { FN_BENCH_RUNS=$lr FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-760} n_gen=64 server_run "$@"; }
        k128_run() { FN_BENCH_RUNS=$lr FN_REQ_TIMEOUT_S=${FN_128K_TIMEOUT_S:-1800} FN_PROMPT_SENTENCES=$s128 n_gen=64 server_run "$@"; }
        rows=()
        if part long; then
            smoke_run "nc-smoke" "${lm[@]}"
            long_run "nc-long-lm"  "${lm[@]}" --moe-preset quality -c 32768
            long_run "nc-64k-lm"   "${lm[@]}" --moe-preset quality -c 65536
            long_run "nc-64k"      --nvme-mode on --moe-preset quality -c 65536
            k128_run "nc-128k-lm"  "${lm[@]}" --moe-preset balanced -c 131072
            rows+=(nc-long-lm nc-64k-lm nc-64k nc-128k-lm)
        fi
        if part kv; then
            k128_run "nc-128k-q4"  "${lm[@]}" --moe-preset balanced -c 131072 "${q4[@]}"
            FLASHNEXT_MIN_CACHE_MIB=2048 \
            k128_run "nc-256k-q4"  "${lm[@]}" --moe-preset balanced -c 262144 "${q4[@]}"
            rows+=(nc-128k-q4 nc-256k-q4)
            echo "# recall: five codes out of a list of ~7,800 tokens (rev 41 board, default order: 5/5)"
            needle_run "nc-recall-q8" "${lm[@]}" --moe-preset quality -c 32768
            needle_run "nc-recall-q4" "${lm[@]}" --moe-preset quality -c 32768 "${q4[@]}"
        fi
        if part chat; then
            FN_REQ_FOLLOWUP=1 FN_BENCH_RUNS=1 FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-760} n_gen=64 \
            server_run "nc-chat-lm" "${lm[@]}" --moe-preset balanced -c 65536
            echo "# second turns: the +turn2 rows' prompt_n is what the server processed again (rev 40.3 board, default order: 84)"
            { grep -E "^nc-chat" "$out" || true; } | sed 's/^/    /'
            rows+=(nc-chat-lm)
        fi
        if part ahead; then
            FLASHNEXT_LM_READAHEAD_MIB=1024 long_run "nc-long-lm-ahead" "${lm[@]}" --moe-preset quality -c 32768
            FLASHNEXT_LM_READAHEAD_MIB=1024 long_run "nc-64k-lm-ahead"  "${lm[@]}" --moe-preset quality -c 65536
            rows+=(nc-long-lm-ahead nc-64k-lm-ahead)
        fi
        if [ ${#rows[@]} -gt 0 ]; then
            for l in "${rows[@]}"; do mode_line "$l"; done
            echo "# layer-major prompts"
            lm_lines "${rows[@]}"
            echo "# summary (rev 41 board, prompt tok/s, lowest MiB available: 32k default order 93.0, 1028; 32k layer-major without"
            echo "#   read-ahead 169.1, 750; 128k default order 79.5, 1106; every row with read-ahead was killed)"
            rev32_summary "${rows[@]}" || true
            room_summary "${rows[@]}" || true
        fi
    else
    if part speed; then
        smoke_run "nc-smoke" --nvme-mode on --moe-layer-major 1
        server_run "nc-balanced"            --nvme-mode on --moe-preset balanced
        server_run "nc-balanced-noroom"     --nvme-mode on --moe-preset balanced --moe-prompt-room off
        server_run "nc-quality"             --nvme-mode on --moe-preset quality
        rows=(nc-balanced nc-balanced-noroom nc-quality)
        for l in "${rows[@]}"; do mode_line "$l"; done
        echo "# NemoChonk summary (rev 40.3 board, client ms a token without / with the room: balanced 56.8 / 47.9,"
        echo "#   quality 101.9 / 81.0)"
        rev32_summary "${rows[@]}" || true
        echo "# memory and the prompt room"
        room_summary "${rows[@]}" || true
    fi
    if part long; then
        long_s=${FN_LONG_SENTENCES:-760}
        s128=${FN_128K_SENTENCES:-1300}
        lr=${FN_LONG_RUNS:-2}
        FN_BENCH_RUNS=$lr FN_PROMPT_SENTENCES=$long_s n_gen=64 server_run "nc-long"          --nvme-mode on --moe-preset quality -c 32768
        FN_BENCH_RUNS=$lr FN_PROMPT_SENTENCES=$long_s n_gen=64 server_run "nc-long-lm"       --nvme-mode on --moe-preset quality -c 32768 --moe-layer-major 1
        FLASHNEXT_LM_READAHEAD_MIB=0 \
        FN_BENCH_RUNS=$lr FN_PROMPT_SENTENCES=$long_s n_gen=64 server_run "nc-long-lm-noahead" --nvme-mode on --moe-preset quality -c 32768 --moe-layer-major 1
        FN_BENCH_RUNS=$lr FN_PROMPT_SENTENCES=$long_s n_gen=64 server_run "nc-64k-lm"        --nvme-mode on --moe-preset quality -c 65536 --moe-layer-major 1
        FN_BENCH_RUNS=1 FN_REQ_TIMEOUT_S=${FN_128K_TIMEOUT_S:-1800} FN_PROMPT_SENTENCES=$s128 n_gen=64 \
        server_run "nc-128k"        --nvme-mode on --moe-preset balanced -c 131072
        FN_BENCH_RUNS=1 FN_REQ_TIMEOUT_S=${FN_128K_TIMEOUT_S:-1800} FN_PROMPT_SENTENCES=$s128 n_gen=64 \
        server_run "nc-128k-lm"     --nvme-mode on --moe-preset balanced -c 131072 --moe-layer-major 1
        lrows=(nc-long nc-long-lm nc-long-lm-noahead nc-64k-lm nc-128k nc-128k-lm)
        for l in "${lrows[@]}"; do mode_line "$l"; done
        echo "# layer-major prompts"
        lm_lines "${lrows[@]}"
        echo "# long prompts (rev 40.3 board: nc-long with the room 90.0 ms a token, prompts 95.6 tok/s; 128k with it 52.1, prompts 78.6)"
        rev32_summary "${lrows[@]}" || true
        room_summary "${lrows[@]}" || true
    fi
    if part kv; then
        s128=${FN_128K_SENTENCES:-1300}
        q4=(-ctk q4_0 -ctv q4_0)
        FN_BENCH_RUNS=1 FN_REQ_TIMEOUT_S=${FN_128K_TIMEOUT_S:-1800} FN_PROMPT_SENTENCES=$s128 n_gen=64 \
        server_run "nc-128k-q4"     --nvme-mode on --moe-preset balanced -c 131072 --moe-layer-major 1 "${q4[@]}"
        FLASHNEXT_MIN_CACHE_MIB=2048 \
        FN_BENCH_RUNS=1 FN_REQ_TIMEOUT_S=${FN_128K_TIMEOUT_S:-1800} FN_PROMPT_SENTENCES=$s128 n_gen=64 \
        server_run "nc-256k-q4"     --nvme-mode on --moe-preset balanced -c 262144 --moe-layer-major 1 "${q4[@]}"
        # on the disk of this folder, not in /tmp (often memory)
        kvdir="$here/kv-offload.tmp"; mkdir -p "$kvdir"
        FN_BENCH_RUNS=1 FN_REQ_TIMEOUT_S=${FN_128K_TIMEOUT_S:-1800} FN_PROMPT_SENTENCES=$s128 n_gen=64 \
        server_run "nc-128k-kvfile" --nvme-mode on --moe-preset balanced -c 131072 --moe-layer-major 1 --kv-offload-dir "$kvdir"
        rmdir "$kvdir" 2>/dev/null || true
        krows=(nc-128k-lm nc-128k-q4 nc-256k-q4 nc-128k-kvfile)
        for l in "${krows[@]}"; do mode_line "$l"; done
        lm_lines "${krows[@]}"
        rev32_summary "${krows[@]}" || true
        room_summary "${krows[@]}" || true
        for l in "${krows[@]}"; do
            { grep -h "llama_kv_cache: size" "$out.$l.log" || true; } | sed "s/.*size =/#   $l: KV/" | cut -c1-150
        done
        echo "# recall: five codes out of a ~9,500-token list"
        needle_run "nc-recall-q8"    --nvme-mode on --moe-preset quality -c 32768 --moe-layer-major 1
        needle_run "nc-recall-q4"    --nvme-mode on --moe-preset quality -c 32768 --moe-layer-major 1 "${q4[@]}"
        needle_run "nc-recall-tm"    --nvme-mode on --moe-preset quality -c 32768
    fi
    if part chat; then
        echo "# second turns (FN_REQ_FOLLOWUP=1): the +turn2 rows' prompt_n is what the server processed again"
        FN_REQ_FOLLOWUP=1 FN_BENCH_RUNS=1 FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-760} n_gen=64 \
        server_run "nc-chat-lm"     --nvme-mode on --moe-preset balanced -c 65536 --moe-layer-major 1
        grep -E "^nc-chat" "$out" | sed 's/^/    /'
        echo "    (rev 40.3 board: 84 tokens processed again, first token after 5.6-5.7 s)"
        room_summary nc-chat-lm || true
    fi
    fi # rev 41
    if [ "$mode" != rev412 ] && [ "$mode" != rev413 ] && [ "$mode" != rev414 ] && [ "$mode" != rev415 ] && part kl && [ -x "$here/llama-perplexity" ]; then
        echo "# KL divergence of q4_0 K/V against q8_0 (the router's own experts in both), 2 x 512 tokens, one at a time"
        kl_base="$out.kld-nc-ref.bin"
        ncr=FLASHNEXT_HOST_RESERVE_MIB=${FN_NC_KLD_RESERVE_MIB:-768}
        kld_run nc-ref "$ncr" FLASHNEXT_NC_EXACT=1 --moe-preset quality-exact -b 512 --kl-divergence-base "$kl_base"
        if [ -s "$kl_base" ]; then
            kv=(-b 512 --kl-divergence-base "$kl_base" --kl-divergence)
            kld_run nc-exact-q4        "$ncr" FLASHNEXT_NC_EXACT=1 --moe-preset quality-exact -ctk q4_0 -ctv q4_0 "${kv[@]}"
            kld_run nc-exact-v4        "$ncr" FLASHNEXT_NC_EXACT=1 --moe-preset quality-exact -ctv q4_0 "${kv[@]}"
            klr=(nc-exact-q4 nc-exact-v4)
            kld_table "${klr[@]}" || true
            kld_speed nc-ref "${klr[@]}"
        fi
        rm -f "$kl_base"
    fi
    echo "# GPU governor at the end: $(fn_gov_status)"
    ;;
rev403)
    # rev 40.3: NemoChonk-Nano only (FN_NEMOCHONK=FILE, first shard; ~2.5 h), with the USB copy when there is one.
    # --moe-prompt-room on now also lifts NemoChonk's context cap to 64k and takes prompts 4096 tokens at a time up to 64k;
    # the room keeps a margin for prompts (adaptive); the indexer scores 512 query tokens at a time (all rows).
    # Parts (FN_PARTS, default "speed long chat"; "kl" adds fixed-text runs of fast and balanced):
    #   speed: smoke questions with the room; balanced, quality and Studio's sampling with and without the room
    #   long:  ~9,500-token prompts at 32k (quality): without the room, with it (4096-token batches), with it and 2048-token
    #          batches, and with 256-token replies; ~16,000-token prompts at 128k (balanced) without and with the room, and
    #          without the indexer chunks
    #   chat:  a second turn after a ~9,500-token prompt (balanced, Studio's 64k with the room): how many tokens the
    #          server processes again and how long until the first token
    printf 'label\trun\tpp_tok_s\tpp_n\ttg_tok_s\ttg_n\n' > "$out"
    export GGML_SCHED_TIMING=128
    export FN_BENCH_RUNS=${FN_BENCH_RUNS:-3}
    echo "# GPU governor: $(fn_gov_status)"
    echo "# CPU governor: $(fn_cpu_gov_info)"
    trap 'restore_gov; on_exit' EXIT
    parts=" ${FN_PARTS:-speed long chat} "
    part() { [[ $parts == *" $1 "* ]]; }
    nc=${FN_NEMOCHONK:-$(fn_find_model '*NemoChonk*Nano*-00001-of-*.gguf')}
    [ -n "$nc" ] || nc=$(fn_find_model '*NemoChonk*Nano*.gguf')
    [ -n "$nc" ] || { echo "# NemoChonk-Nano not found (FN_NEMOCHONK=/path/...-00001-of-00002.gguf)"; exit 1; }
    model=$nc
    echo "# NemoChonk: $nc"
    nc_usb=$(find_usb_copy)
    if [ -n "$nc_usb" ]; then
        echo "# copy on a USB drive: $nc_usb; every row reads it (--moe-mirror auto, as Studio does)"
        export LLAMA_ARG_MOE_MIRROR=auto
    else
        echo "# no copy on a USB drive (<drive>/models/<the shards>): every row reads the M.2 drive only"
    fi
    mode_line() {
        local f="$out.$1.log"
        [ -f "$f" ] || return 0
        echo "#   $1: $( { grep -h "flashnext: preset\|flashnext: nemochonk" "$f" || true; } | sed 's/.*flashnext: //' | cut -c1-160 | tr '\n' ' ')"
    }
    # the prompt room and the memory of each row: compute buffers reserved for prompts, the room measured after the first
    # prompt, the cache at the start, its largest and its last size, shrinks before prompts, the lowest MemAvailable
    room_summary() { # labels...
        python3 - "$out" "$@" <<'PY'
import re, sys, os
out, labels = sys.argv[1], sys.argv[2:]
rows = {}
for line in open(out, errors="replace"):
    f = line.rstrip("\n").split("\t")
    if len(f) >= 6 and f[1] in ("1", "2", "3"):
        try:
            rows.setdefault(f[0], []).append((float(f[2]), float(f[4])))
        except ValueError:
            pass
print("    %-26s %8s %8s %9s %9s %7s %18s %8s %8s %6s %14s" % ("row", "ms/tok", "prompt/s", "compute", "room", "cache", "start/max/end", "pp shr", "lowest", "CPU sp", "resize/moved"))
for l in labels:
    p = f"{out}.{l}.log"
    if not os.path.exists(p):
        continue
    t = open(p, errors="replace").read()
    r = rows.get(l)
    tg = 1000.0/(sum(x[1] for x in r)/len(r)) if r and all(x[1] > 0 for x in r) else 0
    pp = sum(x[0] for x in r)/len(r) if r else 0
    # GPU and host compute buffers of the last reserve (both are system memory on the board)
    cg = re.findall(r"sched_reserve:\s+Vulkan0 compute buffer size =\s+([\d.]+) MiB", t)
    ch = re.findall(r"sched_reserve:\s+Vulkan_Host compute buffer size =\s+([\d.]+) MiB", t)
    comp = [str(float(cg[-1]) + (float(ch[-1]) if ch else 0))] if cg else []
    room = re.findall(r"flashnext prompt room: (\d+) MiB, (\d+) shrinks", t)
    if not room:  # rev 40.1: the room is known at the start, the exit line may be missing (a killed row)
        room = [(x, "?") for x in re.findall(r"flashnext prompt room: prompts need (\d+) MiB", t)]
    start = re.findall(r"flashnext elastic cache: (\d+) MiB committed", t)
    summ = re.findall(r"flashnext elastic cache: (\d+) shrinks, (\d+) grows, now (\d+) MiB, smallest (\d+) MiB of up to (\d+) MiB, lowest MemAvailable seen (-?\d+) MiB", t)
    grown = [int(x) for x in re.findall(r"flashnext elastic cache: [^\n]*?-> (\d+) MiB", t)]
    s = summ[-1] if summ else None
    rz = re.findall(r"flashnext elastic cache: (\d+) ms resizing, (\d+) experts moved", t)
    mg = re.findall(r"prompt margin (\d+) MiB", t)
    st = start[0] if start else "?"
    mx = max(grown + [int(st)]) if st != "?" else "?"
    print("    %-26s %8.1f %8.1f %9s %9s %7s %18s %8s %8s %6s %14s" % (l, tg, pp, ("%.0f MiB" % float(comp[0])) if comp else "-",
          (room[-1][0] + " MiB") if room else "off", (s[4] if s else "-"), "%s/%s/%s" % (st, mx, s[2] if s else "?"),
          room[-1][1] if room else "-", (s[5] + " MiB") if s else "-",
          # decode splits on the CPU (1 = the input embeddings; rev 40's room rows had 29: the experts ran on the CPU)
          (re.findall(r"\(decode\), per graph [\d.]+ ms in compute_splits: [\d.]+ GPU \+ ([\d.]+) CPU splits", t) or ["-"])[-1],
          ("%s ms/%s" % rz[-1]) + ((" m%s" % mg[-1]) if mg else "") if rz else "-"))
PY
    }
    if part speed; then
        smoke_run "nc-smoke" --nvme-mode on --moe-prompt-room on
        server_run "nc-balanced"            --nvme-mode on --moe-preset balanced
        server_run "nc-balanced-room"       --nvme-mode on --moe-preset balanced --moe-prompt-room on
        server_run "nc-quality"             --nvme-mode on --moe-preset quality
        server_run "nc-quality-room"        --nvme-mode on --moe-preset quality --moe-prompt-room on
        FN_REQ_STUDIO=1 server_run "nc-balanced-studio"      --nvme-mode on --moe-preset balanced
        FN_REQ_STUDIO=1 server_run "nc-balanced-studio-room" --nvme-mode on --moe-preset balanced --moe-prompt-room on
        rows=(nc-balanced nc-balanced-room nc-quality nc-quality-room nc-balanced-studio nc-balanced-studio-room)
        for l in "${rows[@]}"; do mode_line "$l"; done
        echo "# NemoChonk summary (rev 40.2 board, client ms a token without / with the room: balanced 66.5 / 50.8,"
        echo "#   quality 84.8 / 63.3, Studio sampling 64.0 / 56.3)"
        rev32_summary "${rows[@]}" || true
        echo "# memory and the prompt room"
        room_summary "${rows[@]}" || true
    fi
    if part long; then
        long_s=${FN_LONG_SENTENCES:-760}
        FN_PROMPT_SENTENCES=$long_s n_gen=64 server_run "nc-long"              --nvme-mode on --moe-preset quality -c 32768
        FN_PROMPT_SENTENCES=$long_s n_gen=64 server_run "nc-long-room"         --nvme-mode on --moe-preset quality -c 32768 --moe-prompt-room on
        FN_PROMPT_SENTENCES=$long_s n_gen=64 server_run "nc-long-room-ub2k"    --nvme-mode on --moe-preset quality -c 32768 --moe-prompt-room on --nvme-ubatch 2048
        FN_PROMPT_SENTENCES=$long_s n_gen=256 server_run "nc-long-g256"        --nvme-mode on --moe-preset quality -c 32768
        FN_PROMPT_SENTENCES=$long_s n_gen=256 server_run "nc-long-g256-room"   --nvme-mode on --moe-preset quality -c 32768 --moe-prompt-room on
        s128=${FN_128K_SENTENCES:-1300}
        FN_BENCH_RUNS=1 FN_REQ_TIMEOUT_S=${FN_128K_TIMEOUT_S:-1800} FN_PROMPT_SENTENCES=$s128 n_gen=64 \
        server_run "nc-128k"        --nvme-mode on --moe-preset balanced -c 131072
        FN_BENCH_RUNS=1 FN_REQ_TIMEOUT_S=${FN_128K_TIMEOUT_S:-1800} FN_PROMPT_SENTENCES=$s128 n_gen=64 \
        server_run "nc-128k-room"   --nvme-mode on --moe-preset balanced -c 131072 --moe-prompt-room on
        FLASHNEXT_INDEXER_CHUNK=0 FN_BENCH_RUNS=1 FN_REQ_TIMEOUT_S=${FN_128K_TIMEOUT_S:-1800} FN_PROMPT_SENTENCES=$s128 n_gen=64 \
        server_run "nc-128k-chunk0" --nvme-mode on --moe-preset balanced -c 131072
        lrows=(nc-long nc-long-room nc-long-room-ub2k nc-long-g256 nc-long-g256-room nc-128k nc-128k-room nc-128k-chunk0)
        for l in "${lrows[@]}"; do mode_line "$l"; done
        echo "# long prompts (rev 40.2 board: nc-long 90.2 ms a token, prompts 66.5 tok/s; with the room and 4096-token batches"
        echo "#   86.9, prompts 94.2; nc-128k 72.5, prompts 73.7, compute buffers 2744 MiB)"
        rev32_summary "${lrows[@]}" || true
        room_summary "${lrows[@]}" || true
    fi
    if part chat; then
        echo "# second turns (FN_REQ_FOLLOWUP=1): the +turn2 rows' prompt_n is what the server processed again"
        FN_REQ_FOLLOWUP=1 FN_BENCH_RUNS=1 FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-760} n_gen=64 \
        server_run "nc-chat"      --nvme-mode on --moe-preset balanced -c 65536
        FN_REQ_FOLLOWUP=1 FN_BENCH_RUNS=1 FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-760} n_gen=64 \
        server_run "nc-chat-room" --nvme-mode on --moe-preset balanced -c 65536 --moe-prompt-room on
        grep -E "^nc-chat" "$out" | sed 's/^/    /'
        room_summary nc-chat nc-chat-room || true
    fi
    if part kl && [ -x "$here/llama-perplexity" ]; then
        echo "# KL divergence against the exact run (router's own experts) and fixed-text decode speed, 2 x 512 tokens, one at a time"
        kl_base="$out.kld-nc-ref.bin"
        ncr=FLASHNEXT_HOST_RESERVE_MIB=${FN_NC_KLD_RESERVE_MIB:-768}
        kld_run nc-ref "$ncr" FLASHNEXT_NC_EXACT=1 --moe-preset quality-exact -b 512 --kl-divergence-base "$kl_base"
        if [ -s "$kl_base" ]; then
            kv=(-b 512 --kl-divergence-base "$kl_base" --kl-divergence)
            kld_run nc-fast            "$ncr" --moe-preset fast "${kv[@]}"
            kld_run nc-balanced        "$ncr" --moe-preset balanced "${kv[@]}"
            klr=(nc-fast nc-balanced)
            kld_table "${klr[@]}" || true
            echo "    (rev 40 board: fast-route 0.384, balanced 0.193, quality 0.073)"
            kld_speed nc-ref "${klr[@]}"
            echo "    (rev 40 board, USB copy: exact 380.8, fast-route 85.3, balanced 96.2, quality 132.2 ms)"
        fi
        rm -f "$kl_base"
    fi
    echo "# GPU governor at the end: $(fn_gov_status)"
    ;;
rev402)
    # rev 40.2: NemoChonk-Nano only (FN_NEMOCHONK=FILE, first shard; ~1.5 h), with the USB copy when there is one.
    # The prompt room now gives back exactly what the compute buffers are about to grow by (rev 40.1: the whole room
    # before every prompt), moves the most valuable experts out of the slots a shrink drops, and allocates growth
    # ahead in the monitor thread. Parts (FN_PARTS, default "speed long"; "kl" adds fixed-text runs of fast and balanced):
    #   speed: smoke questions with the room; balanced, quality and Studio's sampling with and without the room
    #   long:  ~9,500-token prompts at 32k (quality) with 64- and 256-token replies, each with and without the room, and
    #          with 4096-token prompt batches and the room; ~16,000-token prompts at 128k (balanced) with and without it
    printf 'label\trun\tpp_tok_s\tpp_n\ttg_tok_s\ttg_n\n' > "$out"
    export GGML_SCHED_TIMING=128
    export FN_BENCH_RUNS=${FN_BENCH_RUNS:-3}
    echo "# GPU governor: $(fn_gov_status)"
    echo "# CPU governor: $(fn_cpu_gov_info)"
    trap 'restore_gov; on_exit' EXIT
    parts=" ${FN_PARTS:-speed long} "
    part() { [[ $parts == *" $1 "* ]]; }
    nc=${FN_NEMOCHONK:-$(fn_find_model '*NemoChonk*Nano*-00001-of-*.gguf')}
    [ -n "$nc" ] || nc=$(fn_find_model '*NemoChonk*Nano*.gguf')
    [ -n "$nc" ] || { echo "# NemoChonk-Nano not found (FN_NEMOCHONK=/path/...-00001-of-00002.gguf)"; exit 1; }
    model=$nc
    echo "# NemoChonk: $nc"
    nc_usb=$(find_usb_copy)
    if [ -n "$nc_usb" ]; then
        echo "# copy on a USB drive: $nc_usb; every row reads it (--moe-mirror auto, as Studio does)"
        export LLAMA_ARG_MOE_MIRROR=auto
    else
        echo "# no copy on a USB drive (<drive>/models/<the shards>): every row reads the M.2 drive only"
    fi
    mode_line() {
        local f="$out.$1.log"
        [ -f "$f" ] || return 0
        echo "#   $1: $( { grep -h "flashnext: preset\|flashnext: nemochonk" "$f" || true; } | sed 's/.*flashnext: //' | cut -c1-160 | tr '\n' ' ')"
    }
    # the prompt room and the memory of each row: compute buffers reserved for prompts, the room measured after the first
    # prompt, the cache at the start, its largest and its last size, shrinks before prompts, the lowest MemAvailable
    room_summary() { # labels...
        python3 - "$out" "$@" <<'PY'
import re, sys, os
out, labels = sys.argv[1], sys.argv[2:]
rows = {}
for line in open(out, errors="replace"):
    f = line.rstrip("\n").split("\t")
    if len(f) >= 6 and f[1] in ("1", "2", "3"):
        try:
            rows.setdefault(f[0], []).append((float(f[2]), float(f[4])))
        except ValueError:
            pass
print("    %-26s %8s %8s %9s %9s %7s %18s %8s %8s %6s %14s" % ("row", "ms/tok", "prompt/s", "compute", "room", "cache", "start/max/end", "pp shr", "lowest", "CPU sp", "resize/moved"))
for l in labels:
    p = f"{out}.{l}.log"
    if not os.path.exists(p):
        continue
    t = open(p, errors="replace").read()
    r = rows.get(l)
    tg = 1000.0/(sum(x[1] for x in r)/len(r)) if r and all(x[1] > 0 for x in r) else 0
    pp = sum(x[0] for x in r)/len(r) if r else 0
    # GPU and host compute buffers of the last reserve (both are system memory on the board)
    cg = re.findall(r"sched_reserve:\s+Vulkan0 compute buffer size =\s+([\d.]+) MiB", t)
    ch = re.findall(r"sched_reserve:\s+Vulkan_Host compute buffer size =\s+([\d.]+) MiB", t)
    comp = [str(float(cg[-1]) + (float(ch[-1]) if ch else 0))] if cg else []
    room = re.findall(r"flashnext prompt room: (\d+) MiB, (\d+) shrinks", t)
    if not room:  # rev 40.1: the room is known at the start, the exit line may be missing (a killed row)
        room = [(x, "?") for x in re.findall(r"flashnext prompt room: prompts need (\d+) MiB", t)]
    start = re.findall(r"flashnext elastic cache: (\d+) MiB committed", t)
    summ = re.findall(r"flashnext elastic cache: (\d+) shrinks, (\d+) grows, now (\d+) MiB, smallest (\d+) MiB of up to (\d+) MiB, lowest MemAvailable seen (-?\d+) MiB", t)
    grown = [int(x) for x in re.findall(r"flashnext elastic cache: [^\n]*?-> (\d+) MiB", t)]
    s = summ[-1] if summ else None
    rz = re.findall(r"flashnext elastic cache: (\d+) ms resizing, (\d+) experts moved", t)
    mg = re.findall(r"prompt margin (\d+) MiB", t)
    st = start[0] if start else "?"
    mx = max(grown + [int(st)]) if st != "?" else "?"
    print("    %-26s %8.1f %8.1f %9s %9s %7s %18s %8s %8s %6s %14s" % (l, tg, pp, ("%.0f MiB" % float(comp[0])) if comp else "-",
          (room[-1][0] + " MiB") if room else "off", (s[4] if s else "-"), "%s/%s/%s" % (st, mx, s[2] if s else "?"),
          room[-1][1] if room else "-", (s[5] + " MiB") if s else "-",
          # decode splits on the CPU (1 = the input embeddings; rev 40's room rows had 29: the experts ran on the CPU)
          (re.findall(r"\(decode\), per graph [\d.]+ ms in compute_splits: [\d.]+ GPU \+ ([\d.]+) CPU splits", t) or ["-"])[-1],
          ("%s ms/%s" % rz[-1]) + ((" m%s" % mg[-1]) if mg else "") if rz else "-"))
PY
    }
    if part speed; then
        smoke_run "nc-smoke" --nvme-mode on --moe-prompt-room on
        server_run "nc-balanced"            --nvme-mode on --moe-preset balanced
        server_run "nc-balanced-room"       --nvme-mode on --moe-preset balanced --moe-prompt-room on
        server_run "nc-quality"             --nvme-mode on --moe-preset quality
        server_run "nc-quality-room"        --nvme-mode on --moe-preset quality --moe-prompt-room on
        FN_REQ_STUDIO=1 server_run "nc-balanced-studio"      --nvme-mode on --moe-preset balanced
        FN_REQ_STUDIO=1 server_run "nc-balanced-studio-room" --nvme-mode on --moe-preset balanced --moe-prompt-room on
        rows=(nc-balanced nc-balanced-room nc-quality nc-quality-room nc-balanced-studio nc-balanced-studio-room)
        for l in "${rows[@]}"; do mode_line "$l"; done
        echo "# NemoChonk summary (rev 40.1 board, client ms a token without / with the room: balanced 56.3 / 53.6,"
        echo "#   quality 92.3 / 80.3, Studio sampling 66.8 / 66.4)"
        rev32_summary "${rows[@]}" || true
        echo "# memory and the prompt room"
        room_summary "${rows[@]}" || true
    fi
    if part long; then
        long_s=${FN_LONG_SENTENCES:-760}
        FN_PROMPT_SENTENCES=$long_s n_gen=64 server_run "nc-long"           --nvme-mode on --moe-preset quality -c 32768
        FN_PROMPT_SENTENCES=$long_s n_gen=64 server_run "nc-long-room"      --nvme-mode on --moe-preset quality -c 32768 --moe-prompt-room on
        FN_PROMPT_SENTENCES=$long_s n_gen=256 server_run "nc-long-g256"      --nvme-mode on --moe-preset quality -c 32768
        FN_PROMPT_SENTENCES=$long_s n_gen=256 server_run "nc-long-g256-room" --nvme-mode on --moe-preset quality -c 32768 --moe-prompt-room on
        # exploration: prompts read every used expert once per batch (~all 512 a layer at 2048 tokens), so a 4096-token
        # batch halves those reads; its larger compute buffers come out of the cache through the room
        FN_PROMPT_SENTENCES=$long_s n_gen=64 server_run "nc-long-ub4k-room" --nvme-mode on --moe-preset quality -c 32768 --moe-prompt-room on --nvme-ubatch 4096 -b 4096
        s128=${FN_128K_SENTENCES:-1300}
        FN_BENCH_RUNS=1 FN_REQ_TIMEOUT_S=${FN_128K_TIMEOUT_S:-1800} FN_PROMPT_SENTENCES=$s128 n_gen=64 \
        server_run "nc-128k"      --nvme-mode on --moe-preset balanced -c 131072
        FN_BENCH_RUNS=1 FN_REQ_TIMEOUT_S=${FN_128K_TIMEOUT_S:-1800} FN_PROMPT_SENTENCES=$s128 n_gen=64 \
        server_run "nc-128k-room" --nvme-mode on --moe-preset balanced -c 131072 --moe-prompt-room on
        lrows=(nc-long nc-long-room nc-long-g256 nc-long-g256-room nc-long-ub4k-room nc-128k nc-128k-room)
        for l in "${lrows[@]}"; do mode_line "$l"; done
        echo "# long prompts (rev 40.1 board, client ms a token without / with the room: nc-long 86.8 / 94.7,"
        echo "#   nc-128k 74.9 / 92.4)"
        rev32_summary "${lrows[@]}" || true
        room_summary "${lrows[@]}" || true
    fi
    if part kl && [ -x "$here/llama-perplexity" ]; then
        echo "# KL divergence against the exact run (router's own experts) and fixed-text decode speed, 2 x 512 tokens, one at a time"
        kl_base="$out.kld-nc-ref.bin"
        ncr=FLASHNEXT_HOST_RESERVE_MIB=${FN_NC_KLD_RESERVE_MIB:-768}
        kld_run nc-ref "$ncr" FLASHNEXT_NC_EXACT=1 --moe-preset quality-exact -b 512 --kl-divergence-base "$kl_base"
        if [ -s "$kl_base" ]; then
            kv=(-b 512 --kl-divergence-base "$kl_base" --kl-divergence)
            kld_run nc-fast            "$ncr" --moe-preset fast "${kv[@]}"
            kld_run nc-balanced        "$ncr" --moe-preset balanced "${kv[@]}"
            klr=(nc-fast nc-balanced)
            kld_table "${klr[@]}" || true
            echo "    (rev 40 board: fast-route 0.384, balanced 0.193, quality 0.073)"
            kld_speed nc-ref "${klr[@]}"
            echo "    (rev 40 board, USB copy: exact 380.8, fast-route 85.3, balanced 96.2, quality 132.2 ms)"
        fi
        rm -f "$kl_base"
    fi
    echo "# GPU governor at the end: $(fn_gov_status)"
    ;;
rev401)
    # rev 40.1: NemoChonk-Nano only (FN_NEMOCHONK=FILE, first shard; ~1.5 h), with the USB copy when there is one.
    # Rev 40's prompt room sent every decode step to the CPU (the bigger cache made a bank larger than the 4 GiB a GPU
    # op may read) and ran out of memory on long prompts; rev 40.1 caps the banks, measures the room at the full context,
    # gives all of it back before every prompt and does not grow during prompts. Parts (FN_PARTS, default "speed long kl"):
    #   speed: smoke questions with the room; balanced, quality and Studio's sampling with and without the room; fast (rev
    #          40.1: substitution routing by default)
    #   long:  ~9,500-token prompts at 32k (quality) and ~16,000-token prompts at 128k (balanced), with and without the room
    #   kl:    fixed-text runs: exact, fast, balanced
    printf 'label\trun\tpp_tok_s\tpp_n\ttg_tok_s\ttg_n\n' > "$out"
    export GGML_SCHED_TIMING=128
    export FN_BENCH_RUNS=${FN_BENCH_RUNS:-3}
    echo "# GPU governor: $(fn_gov_status)"
    echo "# CPU governor: $(fn_cpu_gov_info)"
    trap 'restore_gov; on_exit' EXIT
    parts=" ${FN_PARTS:-speed long kl} "
    part() { [[ $parts == *" $1 "* ]]; }
    nc=${FN_NEMOCHONK:-$(fn_find_model '*NemoChonk*Nano*-00001-of-*.gguf')}
    [ -n "$nc" ] || nc=$(fn_find_model '*NemoChonk*Nano*.gguf')
    [ -n "$nc" ] || { echo "# NemoChonk-Nano not found (FN_NEMOCHONK=/path/...-00001-of-00002.gguf)"; exit 1; }
    model=$nc
    echo "# NemoChonk: $nc"
    nc_usb=$(find_usb_copy)
    if [ -n "$nc_usb" ]; then
        echo "# copy on a USB drive: $nc_usb; every row reads it (--moe-mirror auto, as Studio does)"
        export LLAMA_ARG_MOE_MIRROR=auto
    else
        echo "# no copy on a USB drive (<drive>/models/<the shards>): every row reads the M.2 drive only"
    fi
    mode_line() {
        local f="$out.$1.log"
        [ -f "$f" ] || return 0
        echo "#   $1: $( { grep -h "flashnext: preset\|flashnext: nemochonk" "$f" || true; } | sed 's/.*flashnext: //' | cut -c1-160 | tr '\n' ' ')"
    }
    # the prompt room and the memory of each row: compute buffers reserved for prompts, the room measured after the first
    # prompt, the cache at the start, its largest and its last size, shrinks before prompts, the lowest MemAvailable
    room_summary() { # labels...
        python3 - "$out" "$@" <<'PY'
import re, sys, os
out, labels = sys.argv[1], sys.argv[2:]
rows = {}
for line in open(out, errors="replace"):
    f = line.rstrip("\n").split("\t")
    if len(f) >= 6 and f[1] in ("1", "2", "3"):
        try:
            rows.setdefault(f[0], []).append((float(f[2]), float(f[4])))
        except ValueError:
            pass
print("    %-26s %8s %8s %9s %9s %7s %18s %8s %8s %6s %14s" % ("row", "ms/tok", "prompt/s", "compute", "room", "cache", "start/max/end", "pp shr", "lowest", "CPU sp", "resize/moved"))
for l in labels:
    p = f"{out}.{l}.log"
    if not os.path.exists(p):
        continue
    t = open(p, errors="replace").read()
    r = rows.get(l)
    tg = 1000.0/(sum(x[1] for x in r)/len(r)) if r and all(x[1] > 0 for x in r) else 0
    pp = sum(x[0] for x in r)/len(r) if r else 0
    # GPU and host compute buffers of the last reserve (both are system memory on the board)
    cg = re.findall(r"sched_reserve:\s+Vulkan0 compute buffer size =\s+([\d.]+) MiB", t)
    ch = re.findall(r"sched_reserve:\s+Vulkan_Host compute buffer size =\s+([\d.]+) MiB", t)
    comp = [str(float(cg[-1]) + (float(ch[-1]) if ch else 0))] if cg else []
    room = re.findall(r"flashnext prompt room: (\d+) MiB, (\d+) shrinks", t)
    if not room:  # rev 40.1: the room is known at the start, the exit line may be missing (a killed row)
        room = [(x, "?") for x in re.findall(r"flashnext prompt room: prompts need (\d+) MiB", t)]
    start = re.findall(r"flashnext elastic cache: (\d+) MiB committed", t)
    summ = re.findall(r"flashnext elastic cache: (\d+) shrinks, (\d+) grows, now (\d+) MiB, smallest (\d+) MiB of up to (\d+) MiB, lowest MemAvailable seen (-?\d+) MiB", t)
    grown = [int(x) for x in re.findall(r"flashnext elastic cache: [^\n]*?-> (\d+) MiB", t)]
    s = summ[-1] if summ else None
    st = start[0] if start else "?"
    mx = max(grown + [int(st)]) if st != "?" else "?"
    print("    %-26s %8.1f %8.1f %9s %9s %7s %18s %8s %8s %6s %14s" % (l, tg, pp, ("%.0f MiB" % float(comp[0])) if comp else "-",
          (room[-1][0] + " MiB") if room else "off", (s[4] if s else "-"), "%s/%s/%s" % (st, mx, s[2] if s else "?"),
          room[-1][1] if room else "-", (s[5] + " MiB") if s else "-",
          # decode splits on the CPU (1 = the input embeddings; rev 40's room rows had 29: the experts ran on the CPU)
          (re.findall(r"\(decode\), per graph [\d.]+ ms in compute_splits: [\d.]+ GPU \+ ([\d.]+) CPU splits", t) or ["-"])[-1],
          ("%s ms/%s" % rz[-1]) + ((" m%s" % mg[-1]) if mg else "") if rz else "-"))
PY
    }
    if part speed; then
        smoke_run "nc-smoke" --nvme-mode on --moe-prompt-room on
        server_run "nc-balanced"            --nvme-mode on --moe-preset balanced
        server_run "nc-balanced-room"       --nvme-mode on --moe-preset balanced --moe-prompt-room on
        server_run "nc-quality"             --nvme-mode on --moe-preset quality
        server_run "nc-quality-room"        --nvme-mode on --moe-preset quality --moe-prompt-room on
        server_run "nc-fast"                --nvme-mode on --moe-preset fast
        FN_REQ_STUDIO=1 server_run "nc-balanced-studio"      --nvme-mode on --moe-preset balanced
        FN_REQ_STUDIO=1 server_run "nc-balanced-studio-room" --nvme-mode on --moe-preset balanced --moe-prompt-room on
        rows=(nc-balanced nc-balanced-room nc-quality nc-quality-room nc-fast nc-balanced-studio nc-balanced-studio-room)
        for l in "${rows[@]}"; do mode_line "$l"; done
        echo "# NemoChonk summary (rev 40 board, decode per token at exit: balanced 68.8 ms, quality 115.2, fast-route 63.5,"
        echo "#   Studio sampling 75.7)"
        rev32_summary "${rows[@]}" || true
        echo "# memory and the prompt room"
        room_summary "${rows[@]}" || true
    fi
    if part long; then
        long_s=${FN_LONG_SENTENCES:-760}
        FN_PROMPT_SENTENCES=$long_s n_gen=64 server_run "nc-long"           --nvme-mode on --moe-preset quality -c 32768
        FN_PROMPT_SENTENCES=$long_s n_gen=64 server_run "nc-long-room"      --nvme-mode on --moe-preset quality -c 32768 --moe-prompt-room on
        s128=${FN_128K_SENTENCES:-1300}
        FN_BENCH_RUNS=1 FN_REQ_TIMEOUT_S=${FN_128K_TIMEOUT_S:-1800} FN_PROMPT_SENTENCES=$s128 n_gen=64 \
        server_run "nc-128k"      --nvme-mode on --moe-preset balanced -c 131072
        FN_BENCH_RUNS=1 FN_REQ_TIMEOUT_S=${FN_128K_TIMEOUT_S:-1800} FN_PROMPT_SENTENCES=$s128 n_gen=64 \
        server_run "nc-128k-room" --nvme-mode on --moe-preset balanced -c 131072 --moe-prompt-room on
        lrows=(nc-long nc-long-room nc-128k nc-128k-room)
        for l in "${lrows[@]}"; do mode_line "$l"; done
        echo "# long prompts (rev 40 board: nc-long 129.8 ms a token, prompts 66 tok/s, lowest 911 MiB; nc-128k 109.2 ms,"
        echo "#   prompts 77 tok/s, cache 4080 MiB, lowest 1522 MiB)"
        rev32_summary "${lrows[@]}" || true
        room_summary "${lrows[@]}" || true
    fi
    if part kl && [ -x "$here/llama-perplexity" ]; then
        echo "# KL divergence against the exact run (router's own experts) and fixed-text decode speed, 2 x 512 tokens, one at a time"
        kl_base="$out.kld-nc-ref.bin"
        ncr=FLASHNEXT_HOST_RESERVE_MIB=${FN_NC_KLD_RESERVE_MIB:-768}
        kld_run nc-ref "$ncr" FLASHNEXT_NC_EXACT=1 --moe-preset quality-exact -b 512 --kl-divergence-base "$kl_base"
        if [ -s "$kl_base" ]; then
            kv=(-b 512 --kl-divergence-base "$kl_base" --kl-divergence)
            kld_run nc-fast            "$ncr" --moe-preset fast "${kv[@]}"
            kld_run nc-balanced        "$ncr" --moe-preset balanced "${kv[@]}"
            klr=(nc-fast nc-balanced)
            kld_table "${klr[@]}" || true
            echo "    (rev 40 board: fast-route 0.384, balanced 0.193, quality 0.073)"
            kld_speed nc-ref "${klr[@]}"
            echo "    (rev 40 board, USB copy: exact 380.8, fast-route 85.3, balanced 96.2, quality 132.2 ms)"
        fi
        rm -f "$kl_base"
    fi
    echo "# GPU governor at the end: $(fn_gov_status)"
    ;;
rev40)
    # rev 40: NemoChonk-Nano only (FN_NEMOCHONK=FILE, first shard; ~2.5 h), reading the USB copy when there is one (as
    # Studio does). Parts (FN_PARTS, default "speed long kl"):
    #   speed: smoke questions; server rows (warm + 3 runs): balanced and quality with and without the prompt room
    #          (--moe-prompt-room on: the cache grows into the prompt-only compute buffers while decoding), balanced at
    #          Studio's 64k context with and without it, quality with read-ahead 1, fast with substitution routing,
    #          Studio's sampling on the CPU and on the GPU (-bs)
    #   long:  ~9,500-token prompts at 32k (quality) with and without the room, and layer-major with the room; 128k context
    #          (balanced, ~16,000-token prompts, warm + 1 run) with and without the room
    #   kl:    fixed-text runs (2 x 512 tokens, one at a time): exact, quality, quality-ra1, two "quality-lite" candidates,
    #          balanced, fast-route
    printf 'label\trun\tpp_tok_s\tpp_n\ttg_tok_s\ttg_n\n' > "$out"
    export GGML_SCHED_TIMING=128
    export FN_BENCH_RUNS=${FN_BENCH_RUNS:-3}
    echo "# GPU governor: $(fn_gov_status)"
    echo "# CPU governor: $(fn_cpu_gov_info)"
    trap 'restore_gov; on_exit' EXIT
    parts=" ${FN_PARTS:-speed long kl} "
    part() { [[ $parts == *" $1 "* ]]; }
    nc=${FN_NEMOCHONK:-$(fn_find_model '*NemoChonk*Nano*-00001-of-*.gguf')}
    [ -n "$nc" ] || nc=$(fn_find_model '*NemoChonk*Nano*.gguf')
    [ -n "$nc" ] || { echo "# NemoChonk-Nano not found (FN_NEMOCHONK=/path/...-00001-of-00002.gguf)"; exit 1; }
    model=$nc
    echo "# NemoChonk: $nc"
    nc_usb=$(find_usb_copy)
    if [ -n "$nc_usb" ]; then
        echo "# copy on a USB drive: $nc_usb; every row reads it (--moe-mirror auto, as Studio does)"
        export LLAMA_ARG_MOE_MIRROR=auto
    else
        echo "# no copy on a USB drive (<drive>/models/<the shards>): every row reads the M.2 drive only"
    fi
    mode_line() {
        local f="$out.$1.log"
        [ -f "$f" ] || return 0
        echo "#   $1: $( { grep -h "flashnext: preset\|flashnext: nemochonk" "$f" || true; } | sed 's/.*flashnext: //' | cut -c1-160 | tr '\n' ' ')"
    }
    # the prompt room and the memory of each row: compute buffers reserved for prompts, the room measured after the first
    # prompt, the cache at the start, its largest and its last size, shrinks before prompts, the lowest MemAvailable
    room_summary() { # labels...
        python3 - "$out" "$@" <<'PY'
import re, sys, os
out, labels = sys.argv[1], sys.argv[2:]
rows = {}
for line in open(out, errors="replace"):
    f = line.rstrip("\n").split("\t")
    if len(f) >= 6 and f[1] in ("1", "2", "3"):
        try:
            rows.setdefault(f[0], []).append((float(f[2]), float(f[4])))
        except ValueError:
            pass
print("    %-26s %8s %8s %9s %9s %7s %18s %8s %8s %6s %14s" % ("row", "ms/tok", "prompt/s", "compute", "room", "cache", "start/max/end", "pp shr", "lowest", "CPU sp", "resize/moved"))
for l in labels:
    p = f"{out}.{l}.log"
    if not os.path.exists(p):
        continue
    t = open(p, errors="replace").read()
    r = rows.get(l)
    tg = 1000.0/(sum(x[1] for x in r)/len(r)) if r and all(x[1] > 0 for x in r) else 0
    pp = sum(x[0] for x in r)/len(r) if r else 0
    # GPU and host compute buffers of the last reserve (both are system memory on the board)
    cg = re.findall(r"sched_reserve:\s+Vulkan0 compute buffer size =\s+([\d.]+) MiB", t)
    ch = re.findall(r"sched_reserve:\s+Vulkan_Host compute buffer size =\s+([\d.]+) MiB", t)
    comp = [str(float(cg[-1]) + (float(ch[-1]) if ch else 0))] if cg else []
    room = re.findall(r"flashnext prompt room: (\d+) MiB, (\d+) shrinks", t)
    if not room:  # rev 40.1: the room is known at the start, the exit line may be missing (a killed row)
        room = [(x, "?") for x in re.findall(r"flashnext prompt room: prompts need (\d+) MiB", t)]
    start = re.findall(r"flashnext elastic cache: (\d+) MiB committed", t)
    summ = re.findall(r"flashnext elastic cache: (\d+) shrinks, (\d+) grows, now (\d+) MiB, smallest (\d+) MiB of up to (\d+) MiB, lowest MemAvailable seen (-?\d+) MiB", t)
    grown = [int(x) for x in re.findall(r"flashnext elastic cache: [^\n]*?-> (\d+) MiB", t)]
    s = summ[-1] if summ else None
    st = start[0] if start else "?"
    mx = max(grown + [int(st)]) if st != "?" else "?"
    print("    %-26s %8.1f %8.1f %9s %9s %7s %18s %8s %8s %6s %14s" % (l, tg, pp, ("%.0f MiB" % float(comp[0])) if comp else "-",
          (room[-1][0] + " MiB") if room else "off", (s[4] if s else "-"), "%s/%s/%s" % (st, mx, s[2] if s else "?"),
          room[-1][1] if room else "-", (s[5] + " MiB") if s else "-",
          # decode splits on the CPU (1 = the input embeddings; rev 40's room rows had 29: the experts ran on the CPU)
          (re.findall(r"\(decode\), per graph [\d.]+ ms in compute_splits: [\d.]+ GPU \+ ([\d.]+) CPU splits", t) or ["-"])[-1],
          ("%s ms/%s" % rz[-1]) + ((" m%s" % mg[-1]) if mg else "") if rz else "-"))
PY
    }
    if part speed; then
        smoke_run "nc-smoke" --nvme-mode on --moe-prompt-room on
        server_run "nc-balanced"            --nvme-mode on --moe-preset balanced
        server_run "nc-balanced-room"       --nvme-mode on --moe-preset balanced --moe-prompt-room on
        server_run "nc-quality"             --nvme-mode on --moe-preset quality
        server_run "nc-quality-room"        --nvme-mode on --moe-preset quality --moe-prompt-room on
        server_run "nc-quality-ra1"         --nvme-mode on --moe-preset quality --moe-read-ahead 1
        server_run "nc-fast-route"          --nvme-mode on --moe-preset fast --moe-route-bias 1 --moe-cache-aware 3
        server_run "nc-balanced-64k"        --nvme-mode on --moe-preset balanced -c 65536
        server_run "nc-balanced-64k-room"   --nvme-mode on --moe-preset balanced -c 65536 --moe-prompt-room on
        FN_REQ_STUDIO=1 server_run "nc-balanced-studio"    --nvme-mode on --moe-preset balanced
        FN_REQ_STUDIO=1 server_run "nc-balanced-studio-bs" --nvme-mode on --moe-preset balanced -bs
        rows=(nc-balanced nc-balanced-room nc-quality nc-quality-room nc-quality-ra1 nc-fast-route nc-balanced-64k
              nc-balanced-64k-room nc-balanced-studio nc-balanced-studio-bs)
        for l in "${rows[@]}"; do mode_line "$l"; done
        echo "# NemoChonk summary (rev 39 board, USB copy: balanced 71.3 ms a token, quality 114.2, quality-ra0 112.7,"
        echo "#   fast 108.2, Studio sampling 77.0 (11.6 ms between tokens))"
        rev32_summary "${rows[@]}" || true
        echo "# memory and the prompt room"
        room_summary "${rows[@]}" || true
    fi
    if part long; then
        long_s=${FN_LONG_SENTENCES:-760}
        FN_PROMPT_SENTENCES=$long_s n_gen=64 server_run "nc-long"           --nvme-mode on --moe-preset quality -c 32768
        FN_PROMPT_SENTENCES=$long_s n_gen=64 server_run "nc-long-room"      --nvme-mode on --moe-preset quality -c 32768 --moe-prompt-room on
        FN_PROMPT_SENTENCES=$long_s n_gen=64 server_run "nc-long-lm1-room"  --nvme-mode on --moe-preset quality -c 32768 --moe-prompt-room on --moe-layer-major 1
        s128=${FN_128K_SENTENCES:-1300}
        FN_BENCH_RUNS=1 FN_REQ_TIMEOUT_S=${FN_128K_TIMEOUT_S:-1800} FN_PROMPT_SENTENCES=$s128 n_gen=64 \
        server_run "nc-128k"      --nvme-mode on --moe-preset balanced -c 131072
        FN_BENCH_RUNS=1 FN_REQ_TIMEOUT_S=${FN_128K_TIMEOUT_S:-1800} FN_PROMPT_SENTENCES=$s128 n_gen=64 \
        server_run "nc-128k-room" --nvme-mode on --moe-preset balanced -c 131072 --moe-prompt-room on
        lrows=(nc-long nc-long-room nc-long-lm1-room nc-128k nc-128k-room)
        for l in "${lrows[@]}"; do mode_line "$l"; done
        echo "# long prompts (rev 39 board: nc-long 134.9 ms a token, prompts 67 tok/s, lowest MemAvailable 767 MiB, 1 shrink)"
        rev32_summary "${lrows[@]}" || true
        room_summary "${lrows[@]}" || true
    fi
    if part kl && [ -x "$here/llama-perplexity" ]; then
        echo "# KL divergence against the exact run (router's own experts) and fixed-text decode speed, 2 x 512 tokens, one at a time"
        kl_base="$out.kld-nc-ref.bin"
        ncr=FLASHNEXT_HOST_RESERVE_MIB=${FN_NC_KLD_RESERVE_MIB:-768}
        kld_run nc-ref "$ncr" FLASHNEXT_NC_EXACT=1 --moe-preset quality-exact -b 512 --kl-divergence-base "$kl_base"
        if [ -s "$kl_base" ]; then
            kv=(-b 512 --kl-divergence-base "$kl_base" --kl-divergence)
            kld_run nc-quality         "$ncr" --moe-preset quality "${kv[@]}"
            kld_run nc-quality-ra1     "$ncr" --moe-preset quality --moe-read-ahead 1 "${kv[@]}"
            kld_run nc-quality-lite    "$ncr" --moe-preset quality --moe-dynamic-k 4:8:0.7 "${kv[@]}"
            kld_run nc-quality-lite-b05 "$ncr" --moe-preset quality --moe-dynamic-k 4:8:0.7 --moe-route-bias 0.5 "${kv[@]}"
            kld_run nc-balanced        "$ncr" --moe-preset balanced "${kv[@]}"
            kld_run nc-fast-route      "$ncr" --moe-preset fast --moe-route-bias 1 --moe-cache-aware 3 "${kv[@]}"
            klr=(nc-quality nc-quality-ra1 nc-quality-lite nc-quality-lite-b05 nc-balanced nc-fast-route)
            kld_table "${klr[@]}" || true
            echo "    (rev 39 board: quality-exact 0.035, quality 0.074, quality-ra0 0.087, balanced 0.201)"
            kld_speed nc-ref "${klr[@]}"
            echo "    (rev 39 board, USB copy: exact 382.1, quality-exact 244.8, quality 145.1 (ra0 138.0), balanced 89.3 ms)"
        fi
        rm -f "$kl_base"
    fi
    echo "# GPU governor at the end: $(fn_gov_status)"
    ;;
rev39)
    # rev 39: NemoChonk-Nano only (FN_NEMOCHONK=FILE, first shard; ~2 h). The rows run as Studio does: the USB copy is read
    # when there is one (--moe-mirror auto). Parts (FN_PARTS, default "speed kl"):
    #   speed: smoke questions; server rows (warm + 3 runs): balanced, quality (read-ahead 2 by default now) and the rev
    #          38.1 quality (-ra0), quality-exact, fast; balanced without the USB copy and with the rev 38 read-ahead
    #          (-pfold); Studio's sampling with the new and the rev 38 top-p; a long prompt
    #   kl:    fixed-text runs (2 x 512 tokens, one at a time) for the KL divergence against the exact run AND as the
    #          speed comparison (the same tokens every time, unlike the replies): exact, quality-exact, quality, quality
    #          -ra0, balanced, balanced-pfold, balanced-nomirror
    printf 'label\trun\tpp_tok_s\tpp_n\ttg_tok_s\ttg_n\n' > "$out"
    export GGML_SCHED_TIMING=128
    export FN_BENCH_RUNS=${FN_BENCH_RUNS:-3}
    echo "# GPU governor: $(fn_gov_status)"
    echo "# CPU governor: $(fn_cpu_gov_info)"
    trap 'restore_gov; on_exit' EXIT
    parts=" ${FN_PARTS:-speed kl} "
    part() { [[ $parts == *" $1 "* ]]; }
    nc=${FN_NEMOCHONK:-$(fn_find_model '*NemoChonk*Nano*-00001-of-*.gguf')}
    [ -n "$nc" ] || nc=$(fn_find_model '*NemoChonk*Nano*.gguf')
    [ -n "$nc" ] || { echo "# NemoChonk-Nano not found (FN_NEMOCHONK=/path/...-00001-of-00002.gguf)"; exit 1; }
    model=$nc
    echo "# NemoChonk: $nc"
    nc_usb=$(find_usb_copy)
    if [ -n "$nc_usb" ]; then
        echo "# copy on a USB drive: $nc_usb; the rows read it (--moe-mirror auto, as Studio does) unless they say -nomirror"
        export LLAMA_ARG_MOE_MIRROR=auto
    else
        echo "# no copy on a USB drive (<drive>/models/<the shards>): every row reads the M.2 drive only, the -nomirror rows are skipped"
    fi
    mode_line() {
        local f="$out.$1.log"
        [ -f "$f" ] || return 0
        echo "#   $1: $( { grep -h "flashnext: preset\|flashnext: nemochonk" "$f" || true; } | sed 's/.*flashnext: //' | cut -c1-160 | tr '\n' ' ')"
        echo "#   $1: $( { grep -h "llama_context: n_ctx  \|MoE cache size" "$f" || true; } | head -n 2 | sed 's/.*\(llama_context: \|impl: *\)//; s/  */ /g' | cut -c1-100 | tr '\n' ';')"
    }
    stats_line() {
        local f="$out.$1.log"
        [ -f "$f" ] || return 0
        { grep -hE "flashnext prefetch: .*predicted|flashnext mirror: .*(read from the copy|also read from)|ubatch <= 8: hits|flashnext decode per token" "$f" || true; } |
            sed 's/^[0-9. ]*[IW] [a-z_]*: /#   '"$1"': /' | cut -c1-230 | tail -n 5
    }
    nomirror=()
    [ -n "$nc_usb" ] && nomirror=(nc-balanced-nomirror)
    if part speed; then
        smoke_run "nc-smoke" --nvme-mode on
        server_run "nc-balanced"            --nvme-mode on --moe-preset balanced
        [ -n "$nc_usb" ] && server_run "nc-balanced-nomirror" --nvme-mode on --moe-preset balanced --moe-mirror off
        FLASHNEXT_PREFETCH_THREADS=2 FLASHNEXT_PREFETCH_MIRROR=0 \
        server_run "nc-balanced-pfold"      --nvme-mode on --moe-preset balanced
        server_run "nc-quality"             --nvme-mode on --moe-preset quality
        server_run "nc-quality-ra0"         --nvme-mode on --moe-preset quality --moe-read-ahead 0
        server_run "nc-quality-exact"       --nvme-mode on --moe-preset quality-exact
        server_run "nc-fast"                --nvme-mode on --moe-preset fast
        FN_REQ_STUDIO=1 server_run "nc-balanced-studio" --nvme-mode on --moe-preset balanced
        FN_REQ_STUDIO=1 LLAMA_TOP_P_FULL_SORT=1 server_run "nc-balanced-studio-oldtopp" --nvme-mode on --moe-preset balanced
        FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-760} n_gen=64 server_run "nc-long" --nvme-mode on --moe-preset quality -c 32768
        rows=(nc-balanced "${nomirror[@]}" nc-balanced-pfold nc-quality nc-quality-ra0 nc-quality-exact nc-fast nc-balanced-studio
              nc-balanced-studio-oldtopp nc-long)
        for l in "${rows[@]}"; do mode_line "$l"; stats_line "$l"; done
        echo "# NemoChonk summary (rev 38.1 board, no USB copy: balanced 84.1 ms a token, quality 157.6, quality-ra2 143.7,"
        echo "#   quality-exact 260.3, fast 122.1; Studio sampling: between tokens 13.0 vs 7.2 ms greedy)"
        rev32_summary "${rows[@]}" || true
    fi
    if part kl && [ -x "$here/llama-perplexity" ]; then
        echo "# KL divergence against the exact run (router's own experts) and fixed-text decode speed, 2 x 512 tokens, one at a time"
        kl_base="$out.kld-nc-ref.bin"
        ncr=FLASHNEXT_HOST_RESERVE_MIB=${FN_NC_KLD_RESERVE_MIB:-768}
        kld_run nc-ref "$ncr" FLASHNEXT_NC_EXACT=1 --moe-preset quality-exact -b 512 --kl-divergence-base "$kl_base"
        if [ -s "$kl_base" ]; then
            kld_run nc-quality-exact  "$ncr" --moe-preset quality-exact -b 512 --kl-divergence-base "$kl_base" --kl-divergence
            kld_run nc-quality        "$ncr" --moe-preset quality -b 512 --kl-divergence-base "$kl_base" --kl-divergence
            kld_run nc-quality-ra0    "$ncr" --moe-preset quality --moe-read-ahead 0 -b 512 --kl-divergence-base "$kl_base" --kl-divergence
            kld_run nc-balanced       "$ncr" --moe-preset balanced -b 512 --kl-divergence-base "$kl_base" --kl-divergence
            kld_run nc-balanced-pfold "$ncr" FLASHNEXT_PREFETCH_THREADS=2 FLASHNEXT_PREFETCH_MIRROR=0 --moe-preset balanced -b 512 --kl-divergence-base "$kl_base" --kl-divergence
            [ -n "$nc_usb" ] && kld_run nc-balanced-nomirror "$ncr" --moe-preset balanced --moe-mirror off -b 512 --kl-divergence-base "$kl_base" --kl-divergence
            kld_table nc-quality-exact nc-quality nc-quality-ra0 nc-balanced nc-balanced-pfold "${nomirror[@]}" || true
            echo "    (rev 38.1 board: quality-exact 0.035, quality 0.080, quality-ra2 0.073, balanced 0.199)"
            kld_speed nc-ref nc-quality-exact nc-quality nc-quality-ra0 nc-balanced nc-balanced-pfold "${nomirror[@]}"
            echo "    (rev 38.1 board, no USB copy: exact 481.9, quality-exact 317.4 (ra2 310.5), quality 172.4 (ra2 161.0), balanced 99.2 ms)"
        fi
        rm -f "$kl_base"
    fi
    echo "# GPU governor at the end: $(fn_gov_status)"
    ;;
rev381)
    # rev 38.1 (llama.cpp b13539): NemoChonk-Nano speed first. FN_PARTS="nc fn ink kl" picks the parts (default all):
    #   nc:   NemoChonk (FN_NEMOCHONK=FILE, first shard): smoke questions; balanced and quality with the rev 38.1 changes
    #         (read-ahead in chunks on 4 threads plus the USB copy, the fused down projection + expert sum with
    #         substitution routing, upstream's command buffer reuse, the top-p sort); each change against the rev 38 way
    #         (-pfold: the read-ahead of rev 38, -noreuse: no command buffer reuse, -studio-oldtopp: the old top-p sort);
    #         candidates: read-ahead in quality (-ra2/-ra4) and more of it in balanced (-ra4), ubatch 1024 (a larger
    #         cache, slower prompts), Studio's sampling (-studio); long prompts; KL of the presets and the candidates
    #   fn:   Flash-Next: the presets and the new read-ahead (regressions after the sync)
    #   ink:  Inkling-2-Mini at 32k (regression check: upstream changed its SWA inputs)
    #   kl:   Flash-Next KL of the presets (rev 37: quality-exact 0.1037, quality 0.206, balanced 0.319)
    printf 'label\trun\tpp_tok_s\tpp_n\ttg_tok_s\ttg_n\n' > "$out"
    export GGML_SCHED_TIMING=128
    echo "# GPU governor: $(fn_gov_status)"
    echo "# CPU governor: $(fn_cpu_gov_info)"
    trap 'restore_gov; on_exit' EXIT
    parts=" ${FN_PARTS:-nc fn ink kl} "
    part() { [[ $parts == *" $1 "* ]]; }
    fn_model=$model
    mode_line() {
        local f="$out.$1.log"
        [ -f "$f" ] || return 0
        echo "#   $1: $( { grep -h "flashnext: NVMe mode for\|flashnext: preset\|flashnext: nemochonk\|flashnext: Vulkan command buffer" "$f" || true; } | sed 's/.*flashnext: //' | cut -c1-200 | tr '\n' ' ')"
        echo "#   $1: $( { grep -h "llama_context: n_ctx  \|llama_context: n_ubatch\|MoE cache size" "$f" || true; } | head -n 3 | sed 's/.*\(llama_context: \|impl: *\)//; s/  */ /g' | cut -c1-100 | tr '\n' ';')"
    }
    stats_line() { # label: routing, read-ahead, mirror, hit rate and I/O lines of a row
        local f="$out.$1.log"
        [ -f "$f" ] || return 0
        { grep -hE "flashnext (route|prefetch): .*(replaced|predicted)|flashnext mirror: .*read from the copy|ubatch <= 8: hits|flashnext I/O: .*MiB/s|flashnext decode: [0-9]+ layer calls|flashnext prefetch: [0-9] thread" "$f" || true; } |
            sed 's/^[0-9. ]*[IW] [a-z_]*: /#   '"$1"': /' | cut -c1-240 | tail -n 7
    }
    # ---- NemoChonk-Nano
    nc=${FN_NEMOCHONK:-$(fn_find_model '*NemoChonk*Nano*-00001-of-*.gguf')}
    [ -n "$nc" ] || nc=$(fn_find_model '*NemoChonk*Nano*.gguf')
    if part nc && [ -n "$nc" ]; then
        echo "# NemoChonk: $nc"
        model=$nc
        nc_usb=$(find_usb_copy)
        [ -n "$nc_usb" ] && echo "# NemoChonk copy on a USB drive: $nc_usb (read by --moe-mirror auto, now by the read-ahead too)" ||
            echo "# no copy of NemoChonk on a USB drive (<drive>/models): the -pfold rows then compare 2 against 4 threads only"
        smoke_run "nc-smoke" --nvme-mode on
        server_run "nc-balanced"                --nvme-mode on --moe-preset balanced
        FLASHNEXT_PREFETCH_THREADS=2 FLASHNEXT_PREFETCH_MIRROR=0 \
        server_run "nc-balanced-pfold"          --nvme-mode on --moe-preset balanced
        server_run "nc-balanced-noreuse"        --nvme-mode on --moe-preset balanced --moe-gpu-replay off
        server_run "nc-balanced-ra4"            --nvme-mode on --moe-preset balanced --moe-read-ahead 4
        server_run "nc-balanced-ub1024"         --nvme-mode on --moe-preset balanced --nvme-ubatch 1024
        FN_REQ_STUDIO=1 server_run "nc-balanced-studio" --nvme-mode on --moe-preset balanced
        FN_REQ_STUDIO=1 LLAMA_TOP_P_FULL_SORT=1 server_run "nc-balanced-studio-oldtopp" --nvme-mode on --moe-preset balanced
        server_run "nc-quality"                 --nvme-mode on --moe-preset quality
        FLASHNEXT_PREFETCH_THREADS=2 FLASHNEXT_PREFETCH_MIRROR=0 \
        server_run "nc-quality-ra2-pfold"       --nvme-mode on --moe-preset quality --moe-read-ahead 2
        server_run "nc-quality-ra2"             --nvme-mode on --moe-preset quality --moe-read-ahead 2
        server_run "nc-quality-ra4"             --nvme-mode on --moe-preset quality --moe-read-ahead 4
        server_run "nc-quality-ub1024"          --nvme-mode on --moe-preset quality --nvme-ubatch 1024
        server_run "nc-quality-exact"           --nvme-mode on --moe-preset quality-exact
        server_run "nc-quality-exact-ra2"       --nvme-mode on --moe-preset quality-exact --moe-read-ahead 2
        server_run "nc-fast"                    --nvme-mode on --moe-preset fast
        FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-760} n_gen=64 server_run "nc-long" --nvme-mode on --moe-preset quality-exact -c 32768
        ncrows=(nc-balanced nc-balanced-pfold nc-balanced-noreuse nc-balanced-ra4 nc-balanced-ub1024 nc-balanced-studio
                nc-balanced-studio-oldtopp nc-quality nc-quality-ra2-pfold nc-quality-ra2 nc-quality-ra4 nc-quality-ub1024
                nc-quality-exact nc-quality-exact-ra2 nc-fast nc-long)
        for l in "${ncrows[@]}"; do mode_line "$l"; stats_line "$l"; done
        echo "# read-ahead and command buffer reuse do not change quality-exact's output"
        same_text nc-quality-exact nc-quality-exact-ra2
        same_text nc-balanced nc-balanced-noreuse
        echo "# NemoChonk summary (rev 37 board: balanced 11.27 tok/s (88.7 ms), mirror 12.96, quality 6.83, quality-exact 3.73, fast 9.43;"
        echo "#   rev 38 Studio logs: balanced 95.4 ms = I/O 57.4 + between layers 26.1 + between tokens 10.6; quality 143.8 = 105.4 + 26.6 + 10.4)"
        rev32_summary "${ncrows[@]}" || true
        if part kl && [ -x "$here/llama-perplexity" ]; then
            echo "# NemoChonk KL divergence against its exact run (router's own experts), 2 x 512 tokens, one token at a time"
            kl_base="$out.kld-nc-ref.bin"
            # the perplexity tool keeps the logits of every token: 262,144 x 4 bytes each (512 MiB at -c 512)
            ncr=FLASHNEXT_HOST_RESERVE_MIB=${FN_NC_KLD_RESERVE_MIB:-768}
            kld_run nc-ref "$ncr" FLASHNEXT_NC_EXACT=1 --moe-preset quality-exact -b 512 --kl-divergence-base "$kl_base"
            if [ -s "$kl_base" ]; then
                kld_run nc-quality-exact     "$ncr" --moe-preset quality-exact -b 512 --kl-divergence-base "$kl_base" --kl-divergence
                kld_run nc-quality-exact-ra2 "$ncr" --moe-preset quality-exact --moe-read-ahead 2 -b 512 --kl-divergence-base "$kl_base" --kl-divergence
                kld_run nc-quality           "$ncr" --moe-preset quality -b 512 --kl-divergence-base "$kl_base" --kl-divergence
                kld_run nc-quality-ra2       "$ncr" --moe-preset quality --moe-read-ahead 2 -b 512 --kl-divergence-base "$kl_base" --kl-divergence
                kld_run nc-balanced          "$ncr" --moe-preset balanced -b 512 --kl-divergence-base "$kl_base" --kl-divergence
                kld_run nc-balanced-ra4      "$ncr" --moe-preset balanced --moe-read-ahead 4 -b 512 --kl-divergence-base "$kl_base" --kl-divergence
                kld_table nc-quality-exact nc-quality-exact-ra2 nc-quality nc-quality-ra2 nc-balanced nc-balanced-ra4 || true
                echo "    (rev 37 board: quality-exact 0.035, quality 0.082, balanced 0.199; quality-exact-ra2 must equal quality-exact)"
            fi
            rm -f "$kl_base"
        fi
        model=$fn_model
    elif part nc; then
        echo "# NemoChonk-Nano not found (FN_NEMOCHONK=/path/...-00001-of-00002.gguf): no NemoChonk rows"
    fi
    # ---- Flash-Next
    if part fn && [ -n "$model" ] && [ -f "$model" ]; then
        echo "# Flash-Next: $model"
        server_run "balanced"        --nvme-mode on --moe-preset balanced
        FLASHNEXT_PREFETCH_THREADS=2 FLASHNEXT_PREFETCH_MIRROR=0 \
        server_run "balanced-pfold"  --nvme-mode on --moe-preset balanced
        server_run "balanced-noreuse" --nvme-mode on --moe-preset balanced --moe-gpu-replay off
        server_run "quality"         --nvme-mode on --moe-preset quality
        server_run "quality-ra2"     --nvme-mode on --moe-preset quality --moe-read-ahead 2
        server_run "quality-exact"   --nvme-mode on --moe-preset quality-exact
        server_run "fast"            --nvme-mode on --moe-preset fast
        fnrows=(balanced balanced-pfold balanced-noreuse quality quality-ra2 quality-exact fast)
        for l in "${fnrows[@]}"; do mode_line "$l"; stats_line "$l"; done
        same_text balanced balanced-noreuse
        echo "# Flash-Next summary (rev 37 board: quality 97.4 ms, quality-exact 213; rev 34: balanced 62.5, replay 59.6)"
        rev32_summary "${fnrows[@]}" || true
    elif part fn; then
        echo "# no Flash-Next model given: no Flash-Next rows"
    fi
    # ---- Inkling-2-Mini (regular mode)
    ink=${INKLING:-$(fn_find_model '*inkling*2*mini*.gguf')}
    if part ink && [ -n "$ink" ]; then
        echo "# Inkling: $ink"
        model=$ink
        server_run "ink-32k" -c 32768 --flash-attn on --ctx-checkpoints 9
        mode_line ink-32k
        echo "# Inkling (rev 37 board: 57.8 tok/s at 32k)"
        rev32_summary ink-32k || true
        model=$fn_model
    elif part ink; then
        echo "# Inkling-2-Mini not found (INKLING=/path/...gguf): no Inkling row"
    fi
    # ---- Flash-Next KL divergence
    if part kl && part fn && [ -n "$model" ] && [ -f "$model" ] && [ -x "$here/llama-perplexity" ]; then
        kctx=${FN_KLD_CTX:-512}
        echo "# Flash-Next KL divergence, ${FN_KLD_CHUNKS:-2} x $kctx tokens of fn-kld-text.txt, one token at a time"
        kl_base="$out.kld-ref.bin"
        kld_run ref --moe-preset quality-exact --moe-dynamic-k off --moe-cache-aware 0 -ctk f16 -ctv f16 -b "$kctx" --kl-divergence-base "$kl_base"
        if [ -s "$kl_base" ]; then
            for p in quality-exact quality balanced; do
                kld_run "$p" --moe-preset "$p" -b "$kctx" --kl-divergence-base "$kl_base" --kl-divergence
            done
            kld_table quality-exact quality balanced || true
            echo "    (rev 37 board: quality-exact 0.1037, quality 0.206, balanced 0.319)"
        fi
        rm -f "$kl_base"
    fi
    echo "# GPU governor at the end: $(fn_gov_status)"
    ;;
rev37|rev38)
    # rev 37 (llama.cpp b13447), rev 38: one run over everything so far. FN_PARTS="ink fn long kl nc" picks the parts (default all):
    #   ink:  Inkling-2-Mini as Studio starts it (regular mode) at 32k and 128k
    #   fn:   Flash-Next presets (balanced, fast, quality, quality-exact), warm start, GPU replay, the USB copy, MTP head
    #   long: Studio's quality launch on a ~9,600-token prompt with and without the vision projector, and quality-exact
    #         token-major against layer-major prompts (the replies must be identical now)
    #   kl:   Flash-Next KL divergence of the presets, and layer-major against token-major (rev 36: 0.126, without the
    #         copy skipping 0; the stale-copy fix must give ~0 with the skipping)
    #   nc:   NemoChonk-Nano (FN_NEMOCHONK=FILE, first shard): smoke questions, presets, the nc3 behaviour
    #         (FLASHNEXT_NC_EXACT=1), layer-major, the USB copy, KL of the presets and of layer-major prompts
    printf 'label\trun\tpp_tok_s\tpp_n\ttg_tok_s\ttg_n\n' > "$out"
    export GGML_SCHED_TIMING=128
    echo "# GPU governor: $(fn_gov_status)"
    echo "# CPU governor: $(fn_cpu_gov_info)"
    trap 'restore_gov; on_exit' EXIT
    parts=" ${FN_PARTS:-ink fn long kl nc} "
    part() { [[ $parts == *" $1 "* ]]; }
    fn_model=$model
    mode_line() {
        local f="$out.$1.log"
        [ -f "$f" ] || return 0
        echo "#   $1: $( { grep -h "flashnext: regular mode: \|flashnext: NVMe mode for\|flashnext: vision projector\|flashnext: --moe-vision\|flashnext: preset\|flashnext: nemochonk" "$f" || true; } | sed 's/.*flashnext: //' | cut -c1-200 | tr '\n' ' ')"
        echo "#   $1: $( { grep -h "llama_context: n_ctx  \|llama_kv_cache: size" "$f" || true; } | head -n 2 | sed 's/.*\(llama_kv_cache: \|llama_context: \)//; s/  */ /g' | cut -c1-100 | tr '\n' ';')"
        echo "#   $1: $( { grep -h "elastic cache: [0-9]* shrinks" "$f" || true; } | tail -n 1 | sed 's/.*flashnext elastic cache: //')"
    }
    stats_line() { # label: the routing, read-ahead, cache-aware and layer-major lines of a row
        local f="$out.$1.log"
        [ -f "$f" ] || return 0
        { grep -hE "flashnext (route|prefetch|cache-aware routing): .*(replaced|predicted|not loaded)|flashnext layer-major: [0-9]|is not the expert|warm start: [0-9]|draft acceptance|flashnext mirror: .*read from the copy" "$f" || true; } |
            sed 's/^[0-9. ]*[IW] [a-z_]*: /#   '"$1"': /' | cut -c1-220 | tail -n 6
    }
    smoke_run() { # label, server args...: three questions with known answers through the chat endpoint
        local label=$1; shift
        echo "# $label: $(fn_wait_mem) MiB available before start"
        while curl -s "localhost:$port/health" > /dev/null 2>&1; do port=$((port + 1)); done
        "$here/llama-server" -m "$model" --port "$port" --no-webui -np 1 -lv 4 "$@" > "$out.$label.log" 2>&1 &
        local pid=$! ok=0 q a e r
        server_pid=$pid
        for _ in $(seq 1 900); do
            curl -s "localhost:$port/health" 2>/dev/null | grep -q ok && { ok=1; break; }
            kill -0 $pid 2>/dev/null || break
            sleep 1
        done
        if [ $ok = 1 ]; then
            local pass=0
            for q in "What is the capital of France? Answer with one word.|paris" "What is 17 * 23? Answer with the number only.|391" \
                     "Translate to German: The cat sleeps on the warm windowsill.|katze"; do
                a=${q%|*}; e=${q##*|}
                r=$(python3 -c 'import json,sys; print(json.dumps({"messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":512,"temperature":0,"chat_template_kwargs":{"reasoning_effort":"low"}}))' "$a" |
                    curl -s --max-time "${FN_REQ_TIMEOUT_S:-600}" "localhost:$port/v1/chat/completions" -H 'Content-Type: application/json' -d @- |
                    python3 -c 'import json,sys
try:
    r=json.load(sys.stdin); m=r["choices"][0]["message"]; t=r.get("timings",{})
    print(((m.get("content") or "").strip().replace("\n"," ")[:160]) + "  [gen %d tok @ %.2f tok/s]" % (t.get("predicted_n",0), t.get("predicted_per_second",0)))
except Exception as ex:
    print("FAILED", ex)' 2>&1)
                if echo "$r" | grep -qi "$e"; then pass=$((pass + 1)); echo "#   $label PASS: $r"; else echo "#   $label FAIL ($a): $r"; fi
            done
            echo "#   $label: $pass/3 answers right"
        else
            echo "#   $label: the server did not start: $(tail -n 2 "$out.$label.log" | tr '\n' ' ' | cut -c1-200)"
        fi
        stop_pid $pid || true
        server_pid=
    }
    # ---- Inkling-2-Mini (regular mode)
    ink=${INKLING:-$(fn_find_model '*inkling*2*mini*.gguf')}
    if part ink && [ -n "$ink" ]; then
        echo "# Inkling: $ink"
        model=$ink
        server_run "ink-32k"  -c 32768  --flash-attn on --ctx-checkpoints 9
        server_run "ink-128k" -c 131072 --flash-attn on --ctx-checkpoints 9
        for l in ink-32k ink-128k; do mode_line "$l"; done
        model=$fn_model
    elif part ink; then
        echo "# Inkling-2-Mini not found (INKLING=/path/...gguf): no Inkling rows"
    fi
    usb=${FN_MIRROR:-$(find_usb_copy)}
    [ -n "$usb" ] && echo "# Flash-Next copy on a USB drive: $usb" || echo "# no copy of Flash-Next on a USB drive (<drive>/models): no Flash-Next mirror row"
    # ---- Flash-Next presets and options
    if part fn; then
        server_run "balanced"        --nvme-mode on --moe-preset balanced
        server_run "fast"            --nvme-mode on --moe-preset fast
        server_run "quality"         --nvme-mode on --moe-preset quality
        server_run "quality-exact"   --nvme-mode on --moe-preset quality-exact
        # the rows before wrote the hot list; this one reads it back at start
        server_run "balanced-warm"   --nvme-mode on --moe-preset balanced --moe-warm on
        server_run "balanced-replay" --nvme-mode on --moe-preset balanced --moe-gpu-replay on
        [ -n "$usb" ] && server_run "balanced-mirror" --nvme-mode on --moe-preset balanced --moe-mirror "$usb"
        mtp=${FN_MTP:-$(ls -1 "$HOME"/.cache/huggingface/hub/models--*[mM][tT][pP]*/snapshots/*/*.gguf "$HOME"/models/*mtp*.gguf 2>/dev/null | grep -vi nemochonk | head -n 1 || true)}
        if [ -n "$mtp" ]; then
            echo "# MTP head: $mtp"
            server_run "quality-exact-mtp2" --nvme-mode on --moe-preset quality-exact --moe-mtp "$mtp" --spec-draft-n-max 2
            same_text quality-exact quality-exact-mtp2
        else
            echo "# no MTP head (FN_MTP=FILE): no MTP row"
        fi
        for l in balanced fast quality quality-exact balanced-warm balanced-replay balanced-mirror quality-exact-mtp2; do mode_line "$l"; stats_line "$l"; done
        same_text balanced balanced-replay
    fi
    # ---- long prompts: Studio's quality launch, the vision projector, layer-major prompts
    if part long; then
        mmproj=${FN_MMPROJ:-$(find -L "$HOME/.cache/huggingface/hub" "$(dirname "$model")" "$HOME/models" -maxdepth 8 -type f -iname '*mmproj*Flash-Next*.gguf' 2>/dev/null | head -n 1 || true)}
        echo "# vision projector: ${mmproj:-not found (FN_MMPROJ=FILE)}"
        mm=(); [ -n "$mmproj" ] && mm=(--mmproj "$mmproj")
        st=(-c 65536 -ctk q8_0 -ctv q8_0 --ctx-checkpoints 9)
        FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-760} n_gen=64 server_run "studio-quality"          --nvme-mode on --moe-preset quality "${st[@]}" "${mm[@]}"
        FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-760} n_gen=64 server_run "studio-quality-novision" --nvme-mode on --moe-preset quality "${st[@]}" "${mm[@]}" --moe-vision off
        FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-760} n_gen=64 server_run "long-exact"              --nvme-mode on --moe-preset quality-exact "${st[@]}" --moe-vision off
        FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-760} n_gen=64 server_run "long-exact-lm1"          --nvme-mode on --moe-preset quality-exact "${st[@]}" --moe-vision off --moe-layer-major 1
        for l in studio-quality studio-quality-novision long-exact long-exact-lm1; do mode_line "$l"; stats_line "$l"; done
        echo "# layer-major prompts must not change the output (quality-exact has no routing by cache contents)"
        same_text long-exact long-exact-lm1
    fi
    echo "# summary (ms/token from the TSV, runs 1 and 2; rev 37: quality 97.4, quality-exact 213, balanced-mirror 62.5, studio-quality 94.5; balanced, fast, replay and lm1 were killed at 700 MiB free)"
    rows=(ink-32k ink-128k balanced fast quality quality-exact balanced-warm balanced-replay balanced-mirror quality-exact-mtp2
          studio-quality studio-quality-novision long-exact long-exact-lm1)
    rev32_summary "${rows[@]}" || true
    # ---- Flash-Next KL divergence
    if part kl && [ -x "$here/llama-perplexity" ]; then
        kctx=${FN_KLD_CTX:-512}
        echo "# Flash-Next KL divergence, ${FN_KLD_CHUNKS:-2} x $kctx tokens of fn-kld-text.txt, one token at a time"
        kl_base="$out.kld-ref.bin"
        kld_run ref --moe-preset quality-exact --moe-dynamic-k off --moe-cache-aware 0 -ctk f16 -ctv f16 -b "$kctx" --kl-divergence-base "$kl_base"
        if [ -s "$kl_base" ]; then
            for p in quality-exact quality balanced; do
                kld_run "$p" --moe-preset "$p" -b "$kctx" --kl-divergence-base "$kl_base" --kl-divergence
            done
            kld_table quality-exact quality balanced || true
            echo "    (rev 35 board: quality-exact 0.1036, balanced 0.3275)"
        fi
        rm -f "$kl_base"
        echo "# layer-major prompts against token-major: 2 x 1024 tokens, ubatches of 256 (rev 36: lm1 0.126; rev 37: 0)"
        lm_base="$out.kld-lmbase.bin"
        lmr=FLASHNEXT_HOST_RESERVE_MIB=${FN_LM_RESERVE_MIB:-1024}
        kld_run lm-off "$lmr" --moe-preset quality-exact -c 1024 -b 1024 --nvme-ubatch 256 --kl-divergence-base "$lm_base"
        if [ -s "$lm_base" ]; then
            kld_run lm1 "$lmr" --moe-preset quality-exact -c 1024 -b 1024 --nvme-ubatch 256 --moe-layer-major 1 --kl-divergence-base "$lm_base" --kl-divergence
            kld_table lm1 || true
            for l in lm1; do
                echo "    $l: $( { grep -h "flashnext layer-major: [0-9]" "$out.kld-$l.log" || true; } | tail -n 1 | sed 's/.*flashnext layer-major: //')"
            done
        fi
        rm -f "$lm_base"
    fi
    # ---- NemoChonk-Nano
    nc=${FN_NEMOCHONK:-$(fn_find_model '*NemoChonk*Nano*-00001-of-*.gguf')}
    [ -n "$nc" ] || nc=$(fn_find_model '*NemoChonk*Nano*.gguf')
    if part nc && [ -n "$nc" ]; then
        echo "# NemoChonk: $nc"
        model=$nc
        nc_usb=$(find_usb_copy)
        smoke_run "nc-smoke" --nvme-mode on
        server_run "nc-balanced"       --nvme-mode on --moe-preset balanced
        server_run "nc-quality"        --nvme-mode on --moe-preset quality
        server_run "nc-quality-exact"  --nvme-mode on --moe-preset quality-exact
        FLASHNEXT_NC_EXACT=1 server_run "nc-exact" --nvme-mode on --moe-preset quality-exact
        server_run "nc-fast"           --nvme-mode on --moe-preset fast
        [ -n "$nc_usb" ] && server_run "nc-balanced-mirror" --nvme-mode on --moe-preset balanced --moe-mirror "$nc_usb"
        FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-760} n_gen=64 server_run "nc-long"     --nvme-mode on --moe-preset quality-exact -c 32768
        FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-760} n_gen=64 server_run "nc-long-lm1" --nvme-mode on --moe-preset quality-exact -c 32768 --moe-layer-major 1
        for l in nc-balanced nc-quality nc-quality-exact nc-exact nc-fast nc-balanced-mirror nc-long nc-long-lm1; do mode_line "$l"; stats_line "$l"; done
        same_text nc-long nc-long-lm1
        echo "# NemoChonk summary"
        rev32_summary nc-balanced nc-quality nc-quality-exact nc-exact nc-fast nc-balanced-mirror nc-long nc-long-lm1 || true
        if part kl && [ -x "$here/llama-perplexity" ]; then
            echo "# NemoChonk KL divergence against its exact run (router's own experts), 2 x 512 tokens, one token at a time"
            kl_base="$out.kld-nc-ref.bin"
            # the perplexity tool keeps the logits of every token: 262,144 x 4 bytes each (512 MiB at -c 512, 1 GiB at 1024)
            ncr=FLASHNEXT_HOST_RESERVE_MIB=${FN_NC_KLD_RESERVE_MIB:-768}
            kld_run nc-ref "$ncr" FLASHNEXT_NC_EXACT=1 --moe-preset quality-exact -b 512 --kl-divergence-base "$kl_base"
            if [ -s "$kl_base" ]; then
                for p in quality-exact quality balanced; do
                    kld_run "nc-$p" "$ncr" --moe-preset "$p" -b 512 --kl-divergence-base "$kl_base" --kl-divergence
                done
                kld_table nc-quality-exact nc-quality nc-balanced || true
            fi
            rm -f "$kl_base"
            lm_base="$out.kld-nc-lmbase.bin"
            nclr=FLASHNEXT_HOST_RESERVE_MIB=${FN_NC_LM_RESERVE_MIB:-1536}
            kld_run nc-lm-off "$nclr" FLASHNEXT_NC_EXACT=1 --moe-preset quality-exact -c 1024 -b 1024 --nvme-ubatch 256 --kl-divergence-base "$lm_base"
            if [ -s "$lm_base" ]; then
                kld_run nc-lm1 "$nclr" FLASHNEXT_NC_EXACT=1 --moe-preset quality-exact -c 1024 -b 1024 --nvme-ubatch 256 --moe-layer-major 1 --kl-divergence-base "$lm_base" --kl-divergence
                kld_table nc-lm1 || true
            fi
            rm -f "$lm_base"
        fi
        model=$fn_model
    elif part nc; then
        echo "# NemoChonk-Nano not found (FN_NEMOCHONK=/path/...-00001-of-00002.gguf): no NemoChonk rows"
    fi
    echo "# GPU governor at the end: $(fn_gov_status)"
    ;;
rev36)
    # rev 36: the fixes from the field logs (Studio's --ctx-checkpoints 9 lowered to 2, the vision projector counted,
    # batch 2048 with Studio's q8_0 KV, --moe-vision off), Inkling-2-Mini's context within the host's memory, and
    # layer-major prompts with the KV views each ubatch had when it was applied (rev 35's board check: KL 0.126)
    printf 'label\trun\tpp_tok_s\tpp_n\ttg_tok_s\ttg_n\n' > "$out"
    export GGML_SCHED_TIMING=128
    echo "# GPU governor: $(fn_gov_status)"
    echo "# CPU governor: $(fn_cpu_gov_info)"
    trap 'restore_gov; on_exit' EXIT
    fn_model=$model
    mode_line() {
        local f="$out.$1.log"
        [ -f "$f" ] || return 0
        echo "#   $1: $( { grep -h "flashnext: regular mode: \|flashnext: NVMe mode for\|flashnext: --ctx-checkpoints\|flashnext: vision projector\|flashnext: --moe-vision\|flashnext: preset" "$f" || true; } | sed 's/.*flashnext: //' | cut -c1-200 | tr '\n' ' ')"
        echo "#   $1: $( { grep -h "llama_context: n_ctx  \|llama_context: n_ubatch\|llama_kv_cache: size" "$f" || true; } | head -n 3 | sed 's/.*\(llama_kv_cache: \|llama_context: \)//; s/  */ /g' | cut -c1-100 | tr '\n' ';')"
        echo "#   $1: $( { grep -h "elastic cache: [0-9]* shrinks" "$f" || true; } | tail -n 1 | sed 's/.*flashnext elastic cache: //')"
    }
    ink=${INKLING:-$(fn_find_model '*inkling*2*mini*.gguf')}
    if [ -n "$ink" ]; then
        echo "# Inkling: $ink"
        model=$ink
        # as Studio launches it (rev 35: -c 131072 gave 113,664 tokens and the kernel killed the server while loading)
        # rev 35's ink-32k stopped answering in its third request with MemAvailable at ~650 MiB and the GPU at 100%
        # (prompt cache up to 1 GiB and 8 checkpoints then; rev 36: 256 MiB and 2)
        server_run "ink-32k"  -c 32768  --flash-attn on --ctx-checkpoints 9
        server_run "ink-64k"  -c 65536  --flash-attn on --ctx-checkpoints 9
        server_run "ink-128k" -c 131072 --flash-attn on --ctx-checkpoints 9
        for l in ink-32k ink-64k ink-128k; do mode_line "$l"; done
        # the kernel's view of the last hour (GPU resets, OOM kills), if the journal is readable without root
        if command -v journalctl > /dev/null; then
            echo "# kernel: $( { journalctl -k -q --no-pager --since "-90 min" 2>/dev/null || true; } | grep -iE "amdgpu.*(timeout|reset|hang|fault)|out of memory|oom-kill" | tail -n 5 | cut -c1-160 | tr '\n' ' ')"
        fi
        model=$fn_model
    else
        echo "# Inkling-2-Mini not found (INKLING=/path/...gguf): no Inkling rows"
    fi
    mmproj=${FN_MMPROJ:-$(find -L "$HOME/.cache/huggingface/hub" "$(dirname "$model")" "$HOME/models" -maxdepth 8 -type f -iname '*mmproj*Flash-Next*.gguf' 2>/dev/null | head -n 1 || true)}
    echo "# vision projector: ${mmproj:-not found (FN_MMPROJ=FILE)}"
    mm=(); [ -n "$mmproj" ] && mm=(--mmproj "$mmproj")
    # Studio's launch of the quality preset: -c 65536, q8_0 KV, --ctx-checkpoints 9, the projector; a ~9,600-token prompt
    FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-760} n_gen=64 server_run "studio-quality"          --nvme-mode on --moe-preset quality -c 65536 -ctk q8_0 -ctv q8_0 --ctx-checkpoints 9 "${mm[@]}"
    FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-760} n_gen=64 server_run "studio-quality-novision" --nvme-mode on --moe-preset quality -c 65536 -ctk q8_0 -ctv q8_0 --ctx-checkpoints 9 "${mm[@]}" --moe-vision off
    FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-760} n_gen=64 server_run "studio-quality-lm1"      --nvme-mode on --moe-preset quality -c 65536 -ctk q8_0 -ctv q8_0 --ctx-checkpoints 9 "${mm[@]}" --moe-layer-major 1
    server_run "balanced" --nvme-mode on --moe-preset balanced -c 65536
    for l in studio-quality studio-quality-novision studio-quality-lm1 balanced; do mode_line "$l"; done
    for l in studio-quality-lm1; do
        [ -f "$out.$l.log" ] || continue
        echo "#   $l: $( { grep -h "flashnext layer-major: [0-9]" "$out.$l.log" || true; } | tail -n 1 | sed 's/.*flashnext layer-major: //')"
    done
    same_text studio-quality studio-quality-lm1
    echo "# summary (ms/token from the TSV, runs 1 and 2; rev 34 quality-long prompts: 55-61 tok/s at batch 2048)"
    rows=(ink-32k ink-64k ink-128k studio-quality studio-quality-novision studio-quality-lm1 balanced)
    rev32_summary "${rows[@]}"
    if [ -x "$here/llama-perplexity" ]; then
        echo "# layer-major prompts against token-major: 2 x 1024 tokens, ubatches of 256 (the KL divergence must be ~0; rev 35: 0.126)"
        lm_base="$out.kld-lmbase.bin"
        lmr=FLASHNEXT_HOST_RESERVE_MIB=${FN_LM_RESERVE_MIB:-1024}
        kld_run lm-off "$lmr" --moe-preset quality-exact -c 1024 -b 1024 --nvme-ubatch 256 --kl-divergence-base "$lm_base"
        if [ -s "$lm_base" ]; then
            kld_run lm1 "$lmr" --moe-preset quality-exact -c 1024 -b 1024 --nvme-ubatch 256 --moe-layer-major 1 --kl-divergence-base "$lm_base" --kl-divergence
            # every used expert copied in each window graph: if this one is ~0 and lm1 is not, the skipping is at fault
            kld_run lm1-noskip "$lmr" FLASHNEXT_LM_SKIP=0 --moe-preset quality-exact -c 1024 -b 1024 --nvme-ubatch 256 --moe-layer-major 1 --kl-divergence-base "$lm_base" --kl-divergence
            kld_table lm1 lm1-noskip || true
            for l in lm1 lm1-noskip; do
                echo "    $l: $( { grep -h "flashnext layer-major: [0-9]" "$out.kld-$l.log" || true; } | tail -n 1 | sed 's/.*flashnext layer-major: //')"
            done
        fi
        rm -f "$lm_base"
    fi
    echo "# GPU governor at the end: $(fn_gov_status)"
    ;;
rev35)
    # rev 35 (llama.cpp b13358): Inkling-2-Mini back in regular mode (the KV estimate counted all 48 layers at the full
    # context, so auto mode streamed its experts and capped it at 32k), contexts above 64k for Flash-Next, the MTP head's KV
    # type, and the new upstream base (shaders compiled when first used; a draft context shares the target's buffers)
    printf 'label\trun\tpp_tok_s\tpp_n\ttg_tok_s\ttg_n\n' > "$out"
    export GGML_SCHED_TIMING=128
    echo "# GPU governor: $(fn_gov_status)"
    echo "# CPU governor: $(fn_cpu_gov_info)"
    mtp=${FN_MTP:-}
    trap 'restore_gov; on_exit' EXIT
    fn_model=$model
    mode_line() { # label -> the launcher's mode decision and the context and KV it chose
        local f="$out.$1.log"
        [ -f "$f" ] || return 0
        echo "#   $1: $( { grep -h "flashnext: regular mode: \|flashnext: NVMe mode for\|flashnext: context \|flashnext: -c " "$f" || true; } | sed 's/.*flashnext: //' | cut -c1-190 | tr '\n' ' ')"
        echo "#   $1: $( { grep -h "llama_context: n_ctx  \|llama_kv_cache: size" "$f" || true; } | head -n 3 | sed 's/.*\(llama_kv_cache: \|llama_context: \)//; s/  */ /g' | cut -c1-110 | tr '\n' ';')"
    }
    ink=${INKLING:-$(fn_find_model '*inkling*2*mini*.gguf')}
    if [ -n "$ink" ]; then
        echo "# Inkling: $ink"
        model=$ink
        # Studio passes -c and --flash-attn on; its Auto context on unified memory is 65536
        server_run "ink-32k"   -c 32768  --flash-attn on
        server_run "ink-64k"   -c 65536  --flash-attn on
        server_run "ink-128k"  -c 131072 --flash-attn on
        # what rev 34's auto mode did with it
        server_run "ink-nvme"  -c 32768  --flash-attn on --nvme-mode on
        for l in ink-32k ink-64k ink-128k ink-nvme; do mode_line "$l"; done
        model=$fn_model
    else
        echo "# Inkling-2-Mini not found (INKLING=/path/...gguf): no Inkling rows"
    fi
    server_run "balanced"        --nvme-mode on --moe-preset balanced -c 65536
    server_run "balanced-128k"   --nvme-mode on --moe-preset balanced -c 131072
    server_run "quality"         --nvme-mode on --moe-preset quality -c 65536
    server_run "quality-exact"   --nvme-mode on --moe-preset quality-exact -c 65536
    for l in balanced balanced-128k quality; do mode_line "$l"; done
    if [ -z "$mtp" ]; then
        mtp=$(ls -1 "$HOME"/.cache/huggingface/hub/models--*[mM][tT][pP]*/snapshots/*/*.gguf "$HOME"/models/*mtp*.gguf 2>/dev/null | head -n 1 || true)
    fi
    if [ -n "$mtp" ]; then
        # rev 35: no extra memory kept free (rev 34's board run needed 768 MiB): the draft context now shares the
        # target's compute buffers (upstream #34202)
        echo "# MTP head: $mtp"
        server_run "balanced-mtp2"      --nvme-mode on --moe-preset balanced      -c 65536 --moe-mtp "$mtp" --spec-draft-n-max 2
        server_run "quality-exact-mtp2" --nvme-mode on --moe-preset quality-exact -c 65536 --moe-mtp "$mtp" --spec-draft-n-max 2
        for l in balanced-mtp2 quality-exact-mtp2; do
            [ -f "$out.$l.log" ] || continue
            echo "#   $l: $( { grep -h "MTP head .* for drafting" "$out.$l.log" || true; } | tail -n 1 | sed 's/.*for drafting/drafting/'); $( { grep -h "draft acceptance" "$out.$l.log" || true; } | tail -n 1 | sed 's/.*draft acceptance/draft acceptance/' | cut -c1-120)"
            echo "#   $l: $( { grep -h "llama_kv_cache: size" "$out.$l.log" || true; } | tail -n 2 | sed 's/.*llama_kv_cache: //' | cut -c1-110 | tr '\n' ' ')"
        done
        same_text quality-exact quality-exact-mtp2
    else
        echo "# no MTP head (hf download ewhacc/qwen38-mtp-outq4_K-expsq4_K, or FN_MTP=FILE): no MTP rows"
    fi
    echo "# summary (ms/token from the TSV, runs 1 and 2)"
    rows=(ink-32k ink-64k ink-128k ink-nvme balanced balanced-128k quality quality-exact balanced-mtp2 quality-exact-mtp2)
    rev32_summary "${rows[@]}"
    if [ -x "$here/llama-perplexity" ]; then
        kctx=${FN_KLD_CTX:-512}
        echo "# KL divergence, ${FN_KLD_CHUNKS:-2} x $kctx tokens of fn-kld-text.txt, one sequence decoded one token at a time"
        kl_base="$out.kld-ref.bin"
        kld_run ref --moe-preset quality-exact --moe-dynamic-k off --moe-cache-aware 0 -ctk f16 -ctv f16 -b "$kctx" --kl-divergence-base "$kl_base"
        if [ -s "$kl_base" ]; then
            kld_run quality-exact --moe-preset quality-exact -b "$kctx" --kl-divergence-base "$kl_base" --kl-divergence
            kld_run balanced      --moe-preset balanced      -b "$kctx" --kl-divergence-base "$kl_base" --kl-divergence
            kld_table quality-exact balanced || true
            echo "    (rev 34 on b13235: quality-exact 0.102, balanced about 0.33)"
        fi
        rm -f "$kl_base"
        echo "# layer-major prompts against token-major: 2 x 1024 tokens, ubatches of 256 (the KL divergence must be ~0)"
        lm_base="$out.kld-lmbase.bin"
        lmr=FLASHNEXT_HOST_RESERVE_MIB=${FN_LM_RESERVE_MIB:-1024}
        kld_run lm-off "$lmr" --moe-preset quality-exact -c 1024 -b 1024 --nvme-ubatch 256 --kl-divergence-base "$lm_base"
        if [ -s "$lm_base" ]; then
            kld_run lm1 "$lmr" --moe-preset quality-exact -c 1024 -b 1024 --nvme-ubatch 256 --moe-layer-major 1 --kl-divergence-base "$lm_base" --kl-divergence
            kld_table lm1 || true
            echo "    lm1: $( { grep -h "flashnext layer-major: [0-9]" "$out.kld-lm1.log" || true; } | tail -n 1 | sed 's/.*flashnext layer-major: //')"
        fi
        rm -f "$lm_base"
    fi
    echo "# GPU governor at the end: $(fn_gov_status)"
    ;;
rev34)
    # rev 34: the new defaults (CPU boost through a utilization clamp, one wait per MoE layer from rev 33), and three
    # experiments from tandem.cpp: warm start (--moe-warm on), layer-major prompts (--moe-layer-major N) and MTP drafting
    # with a separate MTP head (--moe-mtp auto). The output checks: quality-exact old/new readbacks, layer-major prompts
    printf 'label\trun\tpp_tok_s\tpp_n\ttg_tok_s\ttg_n\n' > "$out"
    export GGML_SCHED_TIMING=128
    echo "# GPU governor: $(fn_gov_status)"
    echo "# CPU governor: $(fn_cpu_gov_info)"
    mtp=${FN_MTP:-}
    trap 'restore_gov; on_exit' EXIT
    # FN_SKIP_SPEED=1: only the MTP rows and the KL checks (after a run that stopped before them)
    if [ "${FN_SKIP_SPEED:-0}" != 1 ]; then
    server_run                 "balanced"            --nvme-mode on --moe-preset balanced
    echo "#   $(grep -h "flashnext: CPU boost" "$out.balanced.log" | head -n 1 | sed 's/.*flashnext: //')"
    server_run                 "balanced-noboost"    --nvme-mode on --moe-preset balanced --moe-cpu-boost off
    FLASHNEXT_AUX=0 server_run "balanced-old"        --nvme-mode on --moe-preset balanced --moe-cpu-boost off
    server_run                 "balanced-replay"     --nvme-mode on --moe-preset balanced --moe-gpu-replay on
    # warm start: the rows before wrote the hot list (always written); this one reads it back at start
    server_run                 "balanced-warm"       --nvme-mode on --moe-preset balanced --moe-warm on
    echo "#   $(grep -h "warm start: [0-9]" "$out.balanced-warm.log" | tail -n 1 | sed 's/.*warm start: //')"
    server_run                 "quality"             --nvme-mode on --moe-preset quality
    server_run                 "quality-noboost"     --nvme-mode on --moe-preset quality --moe-cpu-boost off
    server_run                 "quality-exact"       --nvme-mode on --moe-preset quality-exact
    # layer-major prompts: a ~9600-token prompt, token-major against 1-layer windows. The server sends the
    # last ubatch + 4 tokens of a prompt as separate batches (for its context checkpoints), so only the part before
    # them runs layer-major: here ~7500 tokens in batches of 4 ubatches (with layer-major on, the logical batch is 8192)
    FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-760} n_gen=16 server_run "quality-long"     --nvme-mode on --moe-preset quality
    FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-760} n_gen=16 server_run "quality-long-lm1" --nvme-mode on --moe-preset quality --moe-layer-major 1
    # 2-layer windows keep two layers of expert copies at once: on the board (rev 34) MemAvailable fell to 628 MiB and
    # the watchdog stopped the server, so this row is opt-in
    if [ "${FN_LM2:-0}" = 1 ]; then
        FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-760} n_gen=16 server_run "quality-long-lm2" --nvme-mode on --moe-preset quality --moe-layer-major 2
    fi
    if [ "${FN_XLONG:-0}" = 1 ]; then
        FN_PROMPT_SENTENCES=1500 n_gen=16 server_run "quality-xlong"     --nvme-mode on --moe-preset quality
        FN_PROMPT_SENTENCES=1500 n_gen=16 server_run "quality-xlong-lm1" --nvme-mode on --moe-preset quality --moe-layer-major 1
    fi
    for l in quality-long-lm1 quality-long-lm2 quality-xlong-lm1; do
        [ -f "$out.$l.log" ] || continue
        lm=$(grep -h "flashnext layer-major: [0-9]" "$out.$l.log" | tail -n 1 | sed 's/.*flashnext layer-major: //' || true)
        echo "#   $l: ${lm:-layer-major did not run (no prompt batch longer than one ubatch)}"
        if grep -qh "layer-major: not eligible\|memory type not supported" "$out.$l.log"; then
            echo "#   $l: $(grep -h "layer-major: not eligible\|memory type not supported" "$out.$l.log" | head -n 1 | sed 's/.*layer-major: //')"
        fi
    done
    fi
    # MTP drafting with a separate MTP head
    if [ -z "$mtp" ]; then
        mtp=$(ls -1 "$HOME"/.cache/huggingface/hub/models--*[mM][tT][pP]*/snapshots/*/*.gguf "$HOME"/models/*mtp*.gguf 2>/dev/null | head -n 1 || true)
    fi
    if [ -n "$mtp" ]; then
        echo "# MTP head: $mtp"
        # the reference replies for the output check (FN_SKIP_SPEED=1 skipped the row)
        [ -s "$out.quality-exact.1.txt" ] || server_run "quality-exact" --nvme-mode on --moe-preset quality-exact
        # rev 34 counts 256 MiB for the draft context's buffers, but on the board they took ~700 (GPU compute 570 MiB,
        # host compute 133) and the watchdog stopped all three rows; keep the difference free until rev 35 counts it
        export FLASHNEXT_HOST_RESERVE_MIB=${FN_MTP_RESERVE_MIB:-768}
        server_run "balanced-mtp2"      --nvme-mode on --moe-preset balanced      --moe-mtp "$mtp" --spec-draft-n-max 2
        server_run "balanced-mtp1"      --nvme-mode on --moe-preset balanced      --moe-mtp "$mtp" --spec-draft-n-max 1
        server_run "quality-exact-mtp2" --nvme-mode on --moe-preset quality-exact --moe-mtp "$mtp" --spec-draft-n-max 2
        unset FLASHNEXT_HOST_RESERVE_MIB
        for l in balanced-mtp2 balanced-mtp1 quality-exact-mtp2; do
            echo "#   $l: $(grep -h "MTP head .* for drafting" "$out.$l.log" | tail -n 1 | sed 's/.*for drafting/drafting/'); $(grep -h "draft acceptance" "$out.$l.log" | tail -n 1 | sed 's/.*draft acceptance/draft acceptance/' | cut -c1-120)"
        done
        same_text quality-exact quality-exact-mtp2
    else
        echo "# no MTP head found: no MTP rows. For Qwen3.8 (2.5 GiB):"
        echo "#   hf download ewhacc/qwen38-mtp-outq4_K-expsq4_K   (or FN_MTP=/path/to/the.gguf)"
    fi
    echo "# summary (ms/token from the TSV, runs 1 and 2)"
    rows=(balanced balanced-noboost balanced-old balanced-replay balanced-warm quality quality-noboost quality-exact
          quality-long quality-long-lm1 quality-long-lm2 quality-xlong quality-xlong-lm1 balanced-mtp2 balanced-mtp1 quality-exact-mtp2)
    rev32_summary "${rows[@]}" || true
    for l in balanced balanced-old; do
        f=$(latest "$l.log"); [ -n "$f" ] || continue
        d=$(grep -h "flashnext decode: [0-9]" "$f" | tail -n 1 | sed 's/.*flashnext decode: //' || true)
        p=$(grep -h "flashnext pinned readbacks: " "$f" | tail -n 1 | sed 's/.*flashnext pinned readbacks: //' || true)
        echo "#   $l: ${d:-no decode stats logged}${p:+; pinned readbacks $p}"
    done
    for l in balanced balanced-warm; do
        f=$(latest "$l.warm.txt"); [ -n "$f" ] || continue
        echo "#   $l: first request $(awk -F'\t' -v l="$l" '$1==l && $2=="warm" {print $5" tok/s"}' "$out")"
    done
    if [ -x "$here/llama-perplexity" ]; then
        kctx=${FN_KLD_CTX:-512}
        echo "# KL divergence, ${FN_KLD_CHUNKS:-2} x $kctx tokens of fn-kld-text.txt, one sequence decoded one token at a time"
        kl_base="$out.kld-ref.bin"
        kld_run ref --moe-preset quality-exact --moe-dynamic-k off --moe-cache-aware 0 -ctk f16 -ctv f16 -b "$kctx" --kl-divergence-base "$kl_base"
        if [ -s "$kl_base" ]; then
            kb=(-b "$kctx" --kl-divergence-base "$kl_base" --kl-divergence)
            kld_run quality-exact-old FLASHNEXT_AUX=0 --moe-preset quality-exact "${kb[@]}"
            kld_run quality-exact     --moe-preset quality-exact "${kb[@]}"
            kld_table quality-exact-old quality-exact || true
            a=$( { grep -hE "^ +[0-9]+ +[0-9.]+ ±|Mean +KLD" "$out.kld-quality-exact-old.log" 2>/dev/null || true; } | md5sum | cut -c1-12)
            b=$( { grep -hE "^ +[0-9]+ +[0-9.]+ ±|Mean +KLD" "$out.kld-quality-exact.log" 2>/dev/null || true; } | md5sum | cut -c1-12)
            [ "$a" = "$b" ] && echo "    quality-exact: the same KL divergence with the rev 32 and the rev 33 readbacks (as it must be)" \
                            || echo "    quality-exact: DIFFERENT KL divergence with the rev 32 and the rev 33 readbacks"
        fi
        rm -f "$kl_base"
        # layer-major against token-major prompt processing: 2 x 1024 tokens in ubatches of 256. llama-perplexity keeps
        # the logits of every token (n_ctx x 248k vocab x 4 bytes): at 3072 that was 2.9 GiB and the watchdog stopped
        # both runs (rev 34 board), so 1024 tokens (0.95 GiB), with 1 GiB kept free from the expert cache for them
        echo "# layer-major prompts against token-major: 2 x 1024 tokens, ubatches of 256 (the KL divergence must be ~0)"
        lm_base="$out.kld-lmbase.bin"
        lmr=FLASHNEXT_HOST_RESERVE_MIB=${FN_LM_RESERVE_MIB:-1024}
        kld_run lm-off "$lmr" --moe-preset quality-exact -c 1024 -b 1024 --nvme-ubatch 256 --kl-divergence-base "$lm_base"
        if [ -s "$lm_base" ]; then
            kld_run lm1 "$lmr" --moe-preset quality-exact -c 1024 -b 1024 --nvme-ubatch 256 --moe-layer-major 1 --kl-divergence-base "$lm_base" --kl-divergence
            kld_table lm1 || true
            echo "    lm1: $(grep -h "flashnext layer-major: [0-9]" "$out.kld-lm1.log" | tail -n 1 | sed 's/.*flashnext layer-major: //')"
            pt() { grep -ho "[0-9.]* seconds per pass" "$1" 2>/dev/null | head -n 1 | sed 's/ seconds per pass/ s/'; }
            echo "    time per pass (prompt of 1024 tokens): token-major $(pt "$out.kld-lm-off.log"), layer-major $(pt "$out.kld-lm1.log")"
        fi
        rm -f "$lm_base"
    fi
    ;;
rev33)
    # rev 33: the per-layer readbacks (selection, prediction, routing candidates) go through a pinned buffer with one
    # wait per layer, and the slot map is uploaded from pinned memory (before: up to 4 submits and waits per layer).
    # FLASHNEXT_AUX=0 is the rev 32 way. Rows alternate old/new; the output must not change
    printf 'label\trun\tpp_tok_s\tpp_n\ttg_tok_s\ttg_n\n' > "$out"
    export GGML_SCHED_TIMING=128
    echo "# GPU governor: $(fn_gov_status)"
    echo "# CPU governor: $(fn_cpu_gov_info)"
    trap 'restore_gov; [ -n "$cpu_gov_saved" ] && fn_cpu_gov_restore "$cpu_gov_saved"; on_exit' EXIT
    FLASHNEXT_AUX=0 server_run "balanced-old"      --nvme-mode on --moe-preset balanced
    server_run                 "balanced"          --nvme-mode on --moe-preset balanced
    server_run                 "balanced-replay"   --nvme-mode on --moe-preset balanced --moe-gpu-replay on
    FLASHNEXT_AUX=0 server_run "quality-old"       --nvme-mode on --moe-preset quality
    server_run                 "quality"           --nvme-mode on --moe-preset quality
    server_run                 "quality-replay"    --nvme-mode on --moe-preset quality --moe-gpu-replay on
    FLASHNEXT_AUX=0 server_run "quality-exact-old" --nvme-mode on --moe-preset quality-exact
    server_run                 "quality-exact"     --nvme-mode on --moe-preset quality-exact
    echo "# the greedy replies (quality-exact has no routing, so they must match)"
    same_text quality-exact-old quality-exact
    echo "# summary (ms/token from the TSV, runs 1 and 2)"
    rev32_summary balanced-old balanced balanced-replay quality-old quality quality-replay quality-exact-old quality-exact || true
    for l in balanced-old balanced quality-old quality quality-exact-old quality-exact; do
        f=$(latest "$l.log"); [ -n "$f" ] || continue
        echo "#   $l: $(grep -h "flashnext decode: [0-9]" "$f" | tail -n 1 | sed 's/.*flashnext decode: //')"
    done
    for l in balanced-replay quality-replay; do
        f=$(latest "$l.log"); [ -n "$f" ] || continue
        g=$(grep -h "GPU replay: [0-9]" "$f" 2>/dev/null | tail -n 1 | sed 's/.*GPU replay: //' || true)
        echo "#   $l: ${g:-no replay line}"
    done
    if [ -x "$here/llama-perplexity" ]; then
        kctx=${FN_KLD_CTX:-512}
        echo "# KL divergence, ${FN_KLD_CHUNKS:-2} x $kctx tokens of fn-kld-text.txt, one sequence decoded one token at a time"
        kl_base="$out.kld-ref.bin"
        kld_run ref --moe-preset quality-exact --moe-dynamic-k off --moe-cache-aware 0 -ctk f16 -ctv f16 -b "$kctx" --kl-divergence-base "$kl_base"
        if [ -s "$kl_base" ]; then
            kb=(-b "$kctx" --kl-divergence-base "$kl_base" --kl-divergence)
            FLASHNEXT_AUX=0 kld_run quality-exact-old --moe-preset quality-exact "${kb[@]}"
            kld_run quality-exact        --moe-preset quality-exact "${kb[@]}"
            kld_run quality-exact-replay --moe-preset quality-exact --moe-gpu-replay on "${kb[@]}"
            kld_run quality-exact-f16kv  --moe-preset quality-exact -ctk f16 -ctv f16 "${kb[@]}"
            kld_table quality-exact-old quality-exact quality-exact-replay quality-exact-f16kv || true
            for l in quality-exact quality-exact-replay; do
                a=$( { grep -hE "^ +[0-9]+ +[0-9.]+ ±|Mean +KLD" "$out.kld-quality-exact-old.log" 2>/dev/null || true; } | md5sum | cut -c1-12)
                b=$( { grep -hE "^ +[0-9]+ +[0-9.]+ ±|Mean +KLD" "$out.kld-$l.log" 2>/dev/null || true; } | md5sum | cut -c1-12)
                [ "$a" = "$b" ] && echo "    $l: the same KL divergence as quality-exact-old, chunk by chunk (as it must be)" \
                                || echo "    $l: DIFFERENT KL divergence from quality-exact-old"
            done
            g=$(grep -h "GPU replay: [0-9]" "$out.kld-quality-exact-replay.log" 2>/dev/null | tail -n 1 | sed 's/.*GPU replay: //' || true)
            echo "    quality-exact-replay: ${g:-no replay line}"
        fi
        rm -f "$kl_base"
    fi
    ;;
rev32-replay)
    # rev 32.1: the GPU replay only (rev 32 spoiled every capture on the BC-250: with UMA, memsets of host-visible
    # buffers are CPU memsets, now repeated before each replayed submit). Decode speed with and without it, with the CPU
    # governor "performance" too, then the KL divergence of quality-exact with and without it (must be identical)
    printf 'label\trun\tpp_tok_s\tpp_n\ttg_tok_s\ttg_n\n' > "$out"
    export GGML_SCHED_TIMING=128
    echo "# GPU governor: $(fn_gov_status)"
    echo "# CPU governor: $(fn_cpu_gov_info)"
    trap 'restore_gov; [ -n "$cpu_gov_saved" ] && fn_cpu_gov_restore "$cpu_gov_saved"; on_exit' EXIT
    server_run   "balanced"                     --nvme-mode on --moe-preset balanced
    server_run   "balanced-replay"              --nvme-mode on --moe-preset balanced --moe-gpu-replay on
    cpu_perf_row "balanced-replay-cpuperf"      --nvme-mode on --moe-preset balanced --moe-gpu-replay on
    server_run   "quality"                      --nvme-mode on --moe-preset quality
    server_run   "quality-replay"               --nvme-mode on --moe-preset quality --moe-gpu-replay on
    server_run   "quality-exact"                --nvme-mode on --moe-preset quality-exact
    server_run   "quality-exact-replay"         --nvme-mode on --moe-preset quality-exact --moe-gpu-replay on
    echo "# GPU replay: the greedy replies with and without it (quality-exact has no routing, so they must match)"
    same_text quality-exact quality-exact-replay
    echo "# summary (ms/token from the TSV, runs 1 and 2)"
    rev32_summary balanced balanced-replay balanced-replay-cpuperf quality quality-replay quality-exact quality-exact-replay || true
    for l in balanced-replay quality-replay quality-exact-replay; do
        f=$(latest "$l.log"); [ -n "$f" ] || continue
        g=$(grep -h "GPU replay: [0-9]" "$f" 2>/dev/null | tail -n 1 | sed 's/.*GPU replay: //' || true)
        echo "#   $l: ${g:-no replay line}"
    done
    if [ -x "$here/llama-perplexity" ]; then
        kctx=${FN_KLD_CTX:-512}
        echo "# KL divergence, ${FN_KLD_CHUNKS:-2} x $kctx tokens of fn-kld-text.txt, one sequence decoded one token at a time"
        kl_base="$out.kld-ref.bin"
        kld_run ref --moe-preset quality-exact --moe-dynamic-k off --moe-cache-aware 0 -ctk f16 -ctv f16 -b "$kctx" --kl-divergence-base "$kl_base"
        if [ -s "$kl_base" ]; then
            kb=(-b "$kctx" --kl-divergence-base "$kl_base" --kl-divergence)
            kld_run quality-exact        --moe-preset quality-exact "${kb[@]}"
            kld_run quality-exact-replay --moe-preset quality-exact --moe-gpu-replay on "${kb[@]}"
            kld_table quality-exact quality-exact-replay || true
            g=$(grep -h "GPU replay: [0-9]" "$out.kld-quality-exact-replay.log" 2>/dev/null | tail -n 1 | sed 's/.*GPU replay: //' || true)
            echo "    quality-exact-replay: ${g:-no replay line}"
            a=$( { grep -hE "^ +[0-9]+ +[0-9.]+ ±|Mean +KLD" "$out.kld-quality-exact.log" 2>/dev/null || true; } | md5sum | cut -c1-12)
            b=$( { grep -hE "^ +[0-9]+ +[0-9.]+ ±|Mean +KLD" "$out.kld-quality-exact-replay.log" 2>/dev/null || true; } | md5sum | cut -c1-12)
            n=$( { grep -hE "^ +[0-9]+ +[0-9.]+ ±" "$out.kld-quality-exact.log" 2>/dev/null || true; } | wc -l)
            if [ "$n" -gt 0 ] && [ "$a" = "$b" ]; then echo "    quality-exact with and without the replay: the same KL divergence, chunk by chunk (as it must be)"
            elif [ "$n" -eq 0 ]; then echo "    quality-exact with and without the replay: no KL rows to compare"
            else echo "    quality-exact with and without the replay: DIFFERENT KL divergence: the replay changed the output"; fi
        fi
        rm -f "$kl_base"
    fi
    ;;
rev30)
    # rev 30: balanced and quality with substitution routing (B = 1) and a q8_0 KV cache by default, quality-exact (no
    # routing), B = 0.5, the KV cache in F16 for comparison; quality with 2 experts read ahead; the
    # mirror on a USB drive together with routing (if a copy is found); a prompt longer than 4096 tokens with
    # --nvme-ubatch 4096; then the KL divergence (one sequence, one token at a time).
    printf 'label\trun\tpp_tok_s\tpp_n\ttg_tok_s\ttg_n\n' > "$out"
    export GGML_SCHED_TIMING=128
    echo "# governor: $(fn_gov_status)"
    server_run "balanced" --nvme-mode on --moe-preset balanced
    server_run "balanced-route05" --nvme-mode on --moe-preset balanced --moe-route-bias 0.5
    server_run "balanced-noroute" --nvme-mode on --moe-preset balanced --moe-route-bias 0
    server_run "balanced-f16kv" --nvme-mode on --moe-preset balanced -ctk f16 -ctv f16
    server_run "quality" --nvme-mode on --moe-preset quality
    server_run "quality-exact" --nvme-mode on --moe-preset quality-exact
    server_run "quality-ra2" --nvme-mode on --moe-preset quality --moe-read-ahead 2
    server_run "balanced-mirror" --nvme-mode on --moe-preset balanced --moe-mirror auto
    f=$(latest balanced-mirror.log)
    if [ -n "$f" ] && grep -q "found by --moe-mirror auto" "$f"; then
        echo "#   balanced-mirror: $(grep -h "flashnext mirror: [0-9.]* MiB" "$f" | tail -n 1 | sed 's/.*flashnext mirror: //')"
        server_run "quality-mirror" --nvme-mode on --moe-preset quality --moe-mirror auto
    else
        echo "#   balanced-mirror: no copy on a USB drive found ($(grep -h "mirror: auto" "$f" 2>/dev/null | head -n 1 | sed 's/.*mirror: //'))"
    fi
    FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-380} server_run "balanced-long" --nvme-mode on --moe-preset balanced
    FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-380} server_run "balanced-long-ub4096" --nvme-mode on --moe-preset balanced --nvme-ubatch 4096
    for l in balanced balanced-route05 quality quality-ra2 balanced-mirror; do
        f=$(latest "$l.log"); [ -n "$f" ] || continue
        r=$(grep -h "flashnext route: [0-9]" "$f" 2>/dev/null | tail -n 1 | sed 's/.*flashnext route: //' || true)
        p=$(grep -h "flashnext prefetch: [0-9]* predicted" "$f" 2>/dev/null | tail -n 1 | sed 's/.*flashnext prefetch: //' | cut -c1-170 || true)
        echo "#   $l: route ${r:--}"
        [ -n "$p" ] && echo "#   $l: read-ahead $p"
    done
    bal_mib=$(cache_mib_of balanced)
    if [ -x "$here/llama-perplexity" ]; then
        kctx=${FN_KLD_CTX:-512}
        echo "# KL divergence, ${FN_KLD_CHUNKS:-2} x $kctx tokens of fn-kld-text.txt, one sequence decoded one token at a time"
        kl_base="$out.kld-ref.bin"
        kld_run ref --moe-preset quality-exact --moe-dynamic-k off --moe-cache-aware 0 -ctk f16 -ctv f16 -b "$kctx" --kl-divergence-base "$kl_base"
        if [ -s "$kl_base" ]; then
            kb=(-b "$kctx" --kl-divergence-base "$kl_base" --kl-divergence)
            cm=(${bal_mib:+--nvme-cache-mib $bal_mib})
            kld_run balanced           --moe-preset balanced "${cm[@]}" "${kb[@]}"
            kld_run balanced-route05   --moe-preset balanced --moe-route-bias 0.5 "${cm[@]}" "${kb[@]}"
            kld_run balanced-noroute   --moe-preset balanced --moe-route-bias 0 "${cm[@]}" "${kb[@]}"
            kld_run balanced-f16kv     --moe-preset balanced -ctk f16 -ctv f16 "${cm[@]}" "${kb[@]}"
            kld_run quality            --moe-preset quality "${kb[@]}"
            kld_run quality-exact      --moe-preset quality-exact "${kb[@]}"
            kld_table balanced balanced-route05 balanced-noroute balanced-f16kv quality quality-exact || true
        else
            echo "    reference run failed, see $out.kld-ref.log"; tail -n 5 "$out.kld-ref.log" | sed 's/^/    /'
        fi
        rm -f "$kl_base"
    fi
    echo "# governor at the end: $(fn_gov_status)"
    ;;
rev29)
    # rev 29: substitution cache-aware routing (--moe-route-bias B, after AIEngineOnSmallUniMem): while decoding, a cached
    # candidate among the router's top 16 takes the place of an uncached kept expert if its weight is at least e^-B of
    # that expert's (it gets its own weight). Speed rows with and without it (and with the rank-3 drop of balanced off),
    # q8_0 KV (frees memory for the expert cache), a long prompt with --nvme-ubatch 4096, the MTP draft context alone
    # (exact output) if the GGUF has an MTP head; then the KL divergence. Substitution routes single-token ubatches only,
    # so the KL runs here decode one sequence at a time (-b = context; earlier revs ran 4 sequences per ubatch).
    printf 'label\trun\tpp_tok_s\tpp_n\ttg_tok_s\ttg_n\n' > "$out"
    export GGML_SCHED_TIMING=128
    echo "# governor: $(fn_gov_status)"
    server_run "balanced" --nvme-mode on --moe-preset balanced
    server_run "balanced-route1" --nvme-mode on --moe-preset balanced --moe-route-bias 1
    server_run "balanced-noaware-route1" --nvme-mode on --moe-preset balanced --moe-cache-aware 0 --moe-route-bias 1
    server_run "balanced-route2" --nvme-mode on --moe-preset balanced --moe-route-bias 2
    server_run "quality" --nvme-mode on --moe-preset quality
    server_run "quality-route1" --nvme-mode on --moe-preset quality --moe-route-bias 1
    server_run "balanced-kvq8" --nvme-mode on --moe-preset balanced -fa on -ctk q8_0 -ctv q8_0
    FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-60} server_run "balanced-long" --nvme-mode on --moe-preset balanced
    FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-60} server_run "balanced-long-ub4096" --nvme-mode on --moe-preset balanced --nvme-ubatch 4096
    if grep -oE "[0-9.]+ GiB MTP" "$(latest balanced.log)" 2>/dev/null | head -n 1 | awk '{ exit !($1 > 0) }'; then
        server_run "balanced-mtp2" --nvme-mode on --moe-preset balanced --nvme-spec --spec-type draft-mtp --spec-draft-n-max 2
        server_run "balanced-mtp2-routemtp1" --nvme-mode on --moe-preset balanced --nvme-spec --spec-type draft-mtp --spec-draft-n-max 2 --moe-route-bias-mtp 1
    else
        echo "# this GGUF has no MTP head (0.0 GiB MTP): no MTP rows"
    fi
    for l in balanced-route1 balanced-noaware-route1 balanced-route2 quality-route1; do
        f=$(latest "$l.log"); [ -n "$f" ] || continue
        r=$(grep -h "flashnext route: [0-9]" "$f" 2>/dev/null | tail -n 1 | sed 's/.*flashnext route: //' || true)
        echo "#   $l: ${r:-no route statistics in the log}"
    done
    bal_mib=$(cache_mib_of balanced)
    if [ -x "$here/llama-perplexity" ]; then
        kctx=${FN_KLD_CTX:-512}
        echo "# KL divergence, ${FN_KLD_CHUNKS:-2} x $kctx tokens of fn-kld-text.txt, one sequence decoded one token at a time"
        kl_base="$out.kld-ref.bin"
        kld_run ref --moe-preset balanced --moe-dynamic-k off --moe-cache-aware 0 -b "$kctx" --kl-divergence-base "$kl_base"
        if [ -s "$kl_base" ]; then
            kb=(-b "$kctx" --kl-divergence-base "$kl_base" --kl-divergence)
            cm=(${bal_mib:+--nvme-cache-mib $bal_mib})
            kld_run balanced-noaware                --moe-preset balanced --moe-cache-aware 0 "${cm[@]}" "${kb[@]}"
            kld_run balanced-noaware-route1         --moe-preset balanced --moe-cache-aware 0 --moe-route-bias 1 "${cm[@]}" "${kb[@]}"
            kld_run balanced-noaware-route1-renorm  FLASHNEXT_ROUTE_RENORM=1 --moe-preset balanced --moe-cache-aware 0 --moe-route-bias 1 "${cm[@]}" "${kb[@]}"
            kld_run balanced-noaware-route2         --moe-preset balanced --moe-cache-aware 0 --moe-route-bias 2 "${cm[@]}" "${kb[@]}"
            kld_run balanced                        --moe-preset balanced "${cm[@]}" "${kb[@]}"
            kld_run balanced-route1                 --moe-preset balanced --moe-route-bias 1 "${cm[@]}" "${kb[@]}"
            kld_run quality                         --moe-preset quality "${kb[@]}"
            kld_run quality-route1                  --moe-preset quality --moe-route-bias 1 "${kb[@]}"
            kld_run balanced-noaware-kvq8           --moe-preset balanced --moe-cache-aware 0 -fa on -ctk q8_0 -ctv q8_0 "${cm[@]}" "${kb[@]}"
            kld_table balanced-noaware balanced-noaware-route1 balanced-noaware-route1-renorm balanced-noaware-route2 \
                      balanced balanced-route1 quality quality-route1 balanced-noaware-kvq8 || true
        else
            echo "    reference run failed, see $out.kld-ref.log"; tail -n 5 "$out.kld-ref.log" | sed 's/^/    /'
        fi
        rm -f "$kl_base"
    fi
    echo "# governor at the end: $(fn_gov_status)"
    ;;
rev28)
    # rev 28: --moe-mirror DIR, a copy of the model files on a second drive (USB 3) read at the same time as the M.2 drive
    # (PCIe 2.0 x2, ~1 GB/s at most). First the disk test (each drive alone, both at once), then a full compare of the
    # copy (FN_MIRROR_VERIFY=0 skips it), then the presets with and without the copy, and the KL divergence (must match).
    printf 'label\trun\tpp_tok_s\tpp_n\ttg_tok_s\ttg_n\n' > "$out"
    export GGML_SCHED_TIMING=128
    echo "# governor: $(fn_gov_status)"
    shopt -s nullglob
    case "$model" in
        *-00001-of-*.gguf) shards=( "${model%-00001-of-*}"-[0-9][0-9][0-9][0-9][0-9]-of-*.gguf ) ;;
        *) shards=( "$model" ) ;;
    esac
    shopt -u nullglob
    copies=()
    if [ -z "${FN_MIRROR:-}" ]; then
        # rev 29.2: as --moe-mirror auto does, look for the copy on the mounted USB drives (<drive>/models, its
        # subfolders, the drive's top folder)
        want=$(basename "${shards[0]}"); want_size=$(stat -L -c %s "${shards[0]}" 2>/dev/null || echo 0)
        while read -r tgt src; do
            case "$src" in /dev/*) ;; *) continue ;; esac
            tgt=$(printf '%b' "$tgt")
            readlink -f "/sys/class/block/$(basename "$src")" 2>/dev/null | grep -q /usb || continue
            for d in "$tgt/models" "$tgt"/models/*/ "$tgt"; do
                d=${d%/}
                if [ -f "$d/$want" ] && [ "$(stat -c %s "$d/$want")" = "$want_size" ]; then FN_MIRROR=$d; break 2; fi
            done
        done < <(findmnt -rn -o TARGET,SOURCE 2>/dev/null)
        [ -n "${FN_MIRROR:-}" ] && echo "# copy found on a USB drive: $FN_MIRROR"
    fi
    if [ -n "${FN_MIRROR:-}" ]; then
        for f in "${shards[@]}"; do copies+=( "$FN_MIRROR/$(basename "$f")" ); done
    fi
    echo "# model files: ${#shards[@]} ($(du -chL "${shards[@]}" 2>/dev/null | tail -n 1 | cut -f1))"
    echo "#   main drive:   $(df --output=source "${shards[0]}" 2>/dev/null | tail -n 1)  $(dirname "${shards[0]}")"
    if [ ${#copies[@]} -gt 0 ]; then
        echo "#   second drive: $(df --output=source "$FN_MIRROR" 2>/dev/null | tail -n 1)  $FN_MIRROR"
        for c in "${copies[@]}"; do [ -f "$c" ] || { echo "# missing copy: $c"; copies=(); break; }; done
    fi
    echo "# disk test (O_DIRECT random 256 KiB reads)"
    if [ ${#copies[@]} -gt 0 ]; then
        python3 "$here/fn-disk-test.py" --seconds ${FN_DISK_SECONDS:-6} --a "${shards[@]}" --b "${copies[@]}" 2>&1 | sed 's/^/    /' | tee "$out.disk"
    else
        echo "    no FN_MIRROR (a folder with copies of the model files on the second drive): the main drive alone"
        python3 "$here/fn-disk-test.py" --seconds ${FN_DISK_SECONDS:-6} --a "${shards[@]}" 2>&1 | sed 's/^/    /' | tee "$out.disk"
    fi
    if [ ${#copies[@]} -gt 0 ] && [ "${FN_MIRROR_VERIFY:-1}" != 0 ]; then
        echo "# comparing every byte of the copy with the model (FN_MIRROR_VERIFY=0 skips this)"
        ok=1
        for i in "${!shards[@]}"; do
            t0=$(date +%s)
            if cmp --silent "${shards[$i]}" "${copies[$i]}"; then
                echo "    $(basename "${copies[$i]}"): same ($(( $(date +%s) - t0 )) s)"
            else
                echo "    $(basename "${copies[$i]}"): DIFFERENT - copy it again; no mirror rows"; ok=0
            fi
        done
        [ $ok = 1 ] || copies=()
    fi
    server_run "balanced" --nvme-mode on --moe-preset balanced
    if [ ${#copies[@]} -gt 0 ]; then
        server_run "balanced-mirror" --nvme-mode on --moe-preset balanced --moe-mirror "$FN_MIRROR"
        server_run "balanced-mirror-4t" --nvme-mode on --moe-preset balanced --moe-mirror "$FN_MIRROR" --moe-mirror-threads 4
    fi
    server_run "quality-aware4" --nvme-mode on --moe-preset quality --moe-cache-aware 4
    [ ${#copies[@]} -gt 0 ] && server_run "quality-aware4-mirror" --nvme-mode on --moe-preset quality --moe-cache-aware 4 --moe-mirror "$FN_MIRROR"
    server_run "quality" --nvme-mode on --moe-preset quality
    [ ${#copies[@]} -gt 0 ] && server_run "quality-mirror" --nvme-mode on --moe-preset quality --moe-mirror "$FN_MIRROR"
    FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-60} server_run "balanced-long" --nvme-mode on --moe-preset balanced
    [ ${#copies[@]} -gt 0 ] && FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-60} server_run "balanced-long-mirror" --nvme-mode on --moe-preset balanced --moe-mirror "$FN_MIRROR"
    for l in balanced-mirror balanced-mirror-4t quality-aware4-mirror quality-mirror balanced-long-mirror; do
        f=$(latest "$l.log"); [ -n "$f" ] || continue
        r=$(grep -h "flashnext mirror: [0-9.]* MiB" "$f" 2>/dev/null | tail -n 1 | sed 's/.*flashnext mirror: //' || true)
        w=$(grep -h "flashnext mirror: \(no copy\|cannot\|an O_DIRECT\|a read from\)" "$f" 2>/dev/null | head -n 1 | sed 's/.*flashnext mirror: //' || true)
        echo "#   $l: ${r:-no mirror statistics in the log}${w:+ - $w}"
    done
    bal_mib=$(cache_mib_of balanced)
    if [ -x "$here/llama-perplexity" ] && [ ${#copies[@]} -gt 0 ]; then
        echo "# KL divergence, ${FN_KLD_CHUNKS:-2} x ${FN_KLD_CTX:-512} tokens of fn-kld-text.txt decoded one at a time: the copy must not change the output"
        kl_base="$out.kld-ref.bin"
        kld_run ref --moe-preset balanced --moe-dynamic-k off --moe-cache-aware 0 --kl-divergence-base "$kl_base"
        if [ -s "$kl_base" ]; then
            kb=(--kl-divergence-base "$kl_base" --kl-divergence)
            kld_run balanced-noaware        --moe-preset balanced --moe-cache-aware 0 ${bal_mib:+--nvme-cache-mib $bal_mib} "${kb[@]}"
            kld_run balanced-noaware-mirror --moe-preset balanced --moe-cache-aware 0 ${bal_mib:+--nvme-cache-mib $bal_mib} --moe-mirror "$FN_MIRROR" "${kb[@]}"
            kld_table balanced-noaware balanced-noaware-mirror || true
        fi
        rm -f "$kl_base"
    fi
    ;;
rev27)
    # rev 27: rebased on a newer llama.cpp (b13190), with the new defaults (GPU boost 2000 in NVMe mode, overlap, elastic cache
    # without extra growth). A regression check against rev 26 under the governor: the presets, a long prompt, memory pressure,
    # and the KL divergence (rev 22-25: balanced-noaware 0.264825, balanced aware3 ~0.31-0.32 depending on the cache size).
    printf 'label\trun\tpp_tok_s\tpp_n\ttg_tok_s\ttg_n\n' > "$out"
    export GGML_SCHED_TIMING=128
    echo "# governor: $(fn_gov_status)"
    server_run "balanced" --nvme-mode on --moe-preset balanced
    server_run "fast" --nvme-mode on --moe-preset fast
    server_run "quality" --nvme-mode on --moe-preset quality
    server_run "quality-aware4" --nvme-mode on --moe-preset quality --moe-cache-aware 4
    server_run "balanced-noboost" --nvme-mode on --moe-preset balanced --gpu-boost 0
    FN_PROMPT_SENTENCES=${FN_LONG_SENTENCES:-60} server_run "balanced-long" --nvme-mode on --moe-preset balanced
    FN_ROW_HOOK="python3 '$here/fn-memhog.py' --target-free ${FN_HOG_FREE_MIB:-1000} --max 3072 --delay 8 --hold 40" \
    FLASHNEXT_ELASTIC_LOW_MIB=${FN_ELASTIC_LOW_MIB:-1200} \
        server_run "balanced-pressure" --nvme-mode on --moe-preset balanced
    bal_mib=$(cache_mib_of balanced)
    if [ -x "$here/llama-perplexity" ]; then
        echo "# KL divergence, ${FN_KLD_CHUNKS:-2} x ${FN_KLD_CTX:-512} tokens of fn-kld-text.txt decoded one at a time (second half of each chunk scored)"
        kl_base="$out.kld-ref.bin"
        kld_run ref --moe-preset balanced --moe-dynamic-k off --moe-cache-aware 0 --kl-divergence-base "$kl_base"
        if [ -s "$kl_base" ]; then
            kb=(--kl-divergence-base "$kl_base" --kl-divergence)
            kld_run balanced-noaware --moe-preset balanced --moe-cache-aware 0 ${bal_mib:+--nvme-cache-mib $bal_mib} "${kb[@]}"
            kld_run balanced         --moe-preset balanced ${bal_mib:+--nvme-cache-mib $bal_mib} "${kb[@]}"
            kld_run fast             --moe-preset fast "${kb[@]}"
            kld_run quality          --moe-preset quality "${kb[@]}"
            kld_table balanced-noaware balanced fast quality || true
        else
            echo "    reference run failed, see $out.kld-ref.log"; tail -n 5 "$out.kld-ref.log" | sed 's/^/    /'
        fi
        rm -f "$kl_base"
    fi
    echo "# governor at the end: $(fn_gov_status)"
    ;;
rev26)
    # rev 26: Flash-Next under the GPU governor (not pinned). Rev 17-19: the governor holds ~600 MHz during decode (GPU busy
    # ~13%), ~25% slower than pinned at 2000 MHz. Rows: the governor as configured; --gpu-boost 2000 (performance mode
    # over D-Bus while computing); the load target lowered for one row (SetLoadTarget, restored after); overlap off for
    # comparison; quality-aware4 with the boost; the elastic cache growing from what was free while computing; pressure.
    printf 'label\trun\tpp_tok_s\tpp_n\ttg_tok_s\ttg_n\n' > "$out"
    export GGML_SCHED_TIMING=128
    echo "# governor: $(fn_gov_status)"
    case "$(fn_gov_get Enabled)" in
        true) echo "# WARNING: performance mode is on (the clock is pinned): the governor rows do not measure the governor."
              echo "#          Turn it off (busctl ... set-property ... Enabled b false, or restart the governor) and run again." ;;
    esac
    server_run "gov-balanced" --nvme-mode on --moe-preset balanced
    server_run "gov-balanced-boost" --nvme-mode on --moe-preset balanced --gpu-boost ${FN_BOOST_MHZ:-2000}
    server_run "gov-balanced-boost-nooverlap" --nvme-mode on --moe-preset balanced --gpu-boost ${FN_BOOST_MHZ:-2000} --no-moe-overlap
    lt_min=$(fn_gov_get LoadTargetMin); lt_max=$(fn_gov_get LoadTargetMax)
    if [ -n "$lt_min" ] && [ -n "$lt_max" ] && fn_gov_load_target ${FN_LT_MIN:-0.05} ${FN_LT_MAX:-0.20}; then
        lt_restore="$lt_min $lt_max"
        echo "# load target ${FN_LT_MIN:-0.05}..${FN_LT_MAX:-0.20} for the next row (was $lt_min..$lt_max)"
        server_run "gov-balanced-loadtarget" --nvme-mode on --moe-preset balanced || true
        restore_gov
        echo "# load target back to $(fn_gov_get LoadTargetMin)..$(fn_gov_get LoadTargetMax)"
    else
        echo "# load target not settable over D-Bus: no load-target row"
    fi
    server_run "gov-quality-aware4" --nvme-mode on --moe-preset quality --moe-cache-aware 4
    server_run "gov-quality-aware4-boost" --nvme-mode on --moe-preset quality --moe-cache-aware 4 --gpu-boost ${FN_BOOST_MHZ:-2000}
    server_run "gov-balanced-boost-elastic-extra512" --nvme-mode on --moe-preset balanced --gpu-boost ${FN_BOOST_MHZ:-2000} --moe-elastic-cache --moe-cache-extra 512
    FN_ROW_HOOK="python3 '$here/fn-memhog.py' --target-free ${FN_HOG_FREE_MIB:-1000} --max 3072 --delay 8 --hold 40" \
    FLASHNEXT_ELASTIC_LOW_MIB=${FN_ELASTIC_LOW_MIB:-1200} \
        server_run "gov-balanced-boost-elastic-pressure" --nvme-mode on --moe-preset balanced --gpu-boost ${FN_BOOST_MHZ:-2000} --moe-elastic-cache --moe-cache-extra 512
    echo "# governor at the end: $(fn_gov_status)"
    ;;
rev25)
    # rev 25: --moe-overlap (the next split is recorded while its experts are read), speculative decoding kept in NVMe mode
    # (--nvme-spec: n-gram drafts; the MTP head if the GGUF has one), and the elastic cache fixes (over-shrink while the GPU
    # is busy, regrowth all at once, grow gap 256). FN_MODEL2=/path/to.gguf adds rows for a second MoE (e.g. Qwen4-35B-A3B).
    printf 'label\trun\tpp_tok_s\tpp_n\ttg_tok_s\ttg_n\n' > "$out"
    export GGML_SCHED_TIMING=128
    server_run "balanced" --nvme-mode on --moe-preset balanced
    server_run "balanced-overlap" --nvme-mode on --moe-preset balanced --moe-overlap
    server_run "quality-aware4" --nvme-mode on --moe-preset quality --moe-cache-aware 4
    server_run "quality-aware4-overlap" --nvme-mode on --moe-preset quality --moe-cache-aware 4 --moe-overlap
    server_run "balanced-ngram" --nvme-mode on --moe-preset balanced --nvme-spec --spec-type ngram-mod
    has_mtp() { # label: the GGUF of that row has an MTP block (log: "x GiB MTP not loaded" with x > 0)
        local f; f=$(latest "$1.log")
        [ -n "$f" ] && grep -oE "[0-9.]+ GiB MTP" "$f" 2>/dev/null | head -n 1 | awk '{ exit !($1 > 0) }'
    }
    if has_mtp balanced; then
        server_run "balanced-mtp1" --nvme-mode on --moe-preset balanced --nvme-spec --spec-type draft-mtp --spec-draft-n-max 1
        server_run "balanced-mtp2" --nvme-mode on --moe-preset balanced --nvme-spec --spec-type draft-mtp --spec-draft-n-max 2
    else
        echo "# this GGUF has no MTP head (0.0 GiB MTP): no MTP rows"
    fi
    server_run "balanced-elastic-extra512" --nvme-mode on --moe-preset balanced --moe-elastic-cache --moe-cache-extra 512
    FN_ROW_HOOK="python3 '$here/fn-memhog.py' --target-free ${FN_HOG_FREE_MIB:-1000} --max 3072 --delay 8 --hold 40" \
    FLASHNEXT_ELASTIC_LOW_MIB=${FN_ELASTIC_LOW_MIB:-1200} \
        server_run "balanced-elastic-pressure" --nvme-mode on --moe-preset balanced --moe-elastic-cache --moe-cache-extra 512
    bal_mib=$(cache_mib_of balanced)
    if [ -x "$here/llama-perplexity" ]; then
        echo "# KL divergence, ${FN_KLD_CHUNKS:-2} x ${FN_KLD_CTX:-512} tokens of fn-kld-text.txt decoded one at a time (second half of each chunk scored)"
        kl_base="$out.kld-ref.bin"
        kld_run ref --moe-preset balanced --moe-dynamic-k off --moe-cache-aware 0 --kl-divergence-base "$kl_base"
        if [ -s "$kl_base" ]; then
            kb=(--kl-divergence-base "$kl_base" --kl-divergence)
            # --moe-overlap must not change the output
            kld_run balanced-noaware          --moe-preset balanced --moe-cache-aware 0 ${bal_mib:+--nvme-cache-mib $bal_mib} "${kb[@]}"
            kld_run balanced-noaware-overlap  --moe-preset balanced --moe-cache-aware 0 ${bal_mib:+--nvme-cache-mib $bal_mib} --moe-overlap "${kb[@]}"
            kld_run balanced                  --moe-preset balanced ${bal_mib:+--nvme-cache-mib $bal_mib} "${kb[@]}"
            kld_run balanced-overlap          --moe-preset balanced ${bal_mib:+--nvme-cache-mib $bal_mib} --moe-overlap "${kb[@]}"
            kld_table balanced-noaware balanced-noaware-overlap balanced balanced-overlap || true
        else
            echo "    reference run failed, see $out.kld-ref.log"; tail -n 5 "$out.kld-ref.log" | sed 's/^/    /'
        fi
        rm -f "$kl_base"
    fi
    if [ -n "${FN_MODEL2:-}" ] && [ -f "$FN_MODEL2" ]; then
        echo "# second model: $FN_MODEL2"
        model_main=$model; model=$FN_MODEL2
        server_run "m2-balanced" --nvme-mode auto --moe-preset balanced
        server_run "m2-full" --nvme-mode auto --moe-preset balanced --moe-dynamic-k off --moe-cache-aware 0
        server_run "m2-full-overlap" --nvme-mode auto --moe-preset balanced --moe-dynamic-k off --moe-cache-aware 0 --moe-overlap
        # NVMe mode logs the MTP size; in regular mode (the model fits) look for the key in the GGUF header
        if has_mtp m2-balanced || head -c 33554432 "$FN_MODEL2" 2>/dev/null | grep -aq "nextn_predict_layers"; then
            server_run "m2-full-mtp1" --nvme-mode auto --moe-preset balanced --moe-dynamic-k off --moe-cache-aware 0 --nvme-spec --spec-type draft-mtp --spec-draft-n-max 1
            server_run "m2-full-mtp2" --nvme-mode auto --moe-preset balanced --moe-dynamic-k off --moe-cache-aware 0 --nvme-spec --spec-type draft-mtp --spec-draft-n-max 2
        fi
        model=$model_main
    fi
    ;;
elastic)
    # rev 24: the elastic expert cache (sparse Vulkan buffers, --moe-elastic-cache). Speed with and without it, growing into
    # free memory (--moe-cache-extra), and shrinking under memory pressure from fn-memhog.py while it decodes; then whether
    # the output changes (KL divergence), also with a smaller plain cache. ~35 min.
    printf 'label\trun\tpp_tok_s\tpp_n\ttg_tok_s\ttg_n\n' > "$out"
    export GGML_SCHED_TIMING=128
    server_run "balanced" --nvme-mode on --moe-preset balanced
    server_run "balanced-elastic" --nvme-mode on --moe-preset balanced --moe-elastic-cache
    server_run "balanced-elastic-extra512" --nvme-mode on --moe-preset balanced --moe-elastic-cache --moe-cache-extra 512
    # memory pressure: the hog takes memory until MemAvailable is down to 1000 MiB and holds it ~40 s; the cache gives memory
    # back below 1200 MiB (well above the watchdog's FN_MIN_FREE_MIB)
    FN_ROW_HOOK="python3 '$here/fn-memhog.py' --target-free ${FN_HOG_FREE_MIB:-1000} --max 3072 --delay 8 --hold 40" \
    FLASHNEXT_ELASTIC_LOW_MIB=${FN_ELASTIC_LOW_MIB:-1200} \
        server_run "balanced-elastic-pressure" --nvme-mode on --moe-preset balanced --moe-elastic-cache --moe-cache-extra 512
    bal_mib=$(cache_mib_of balanced)
    if [ -x "$here/llama-perplexity" ]; then
        echo "# KL divergence, ${FN_KLD_CHUNKS:-2} x ${FN_KLD_CTX:-512} tokens of fn-kld-text.txt decoded one at a time (second half of each chunk scored)"
        kl_base="$out.kld-ref.bin"
        kld_run ref --moe-preset balanced --moe-dynamic-k off --moe-cache-aware 0 --kl-divergence-base "$kl_base"
        if [ -s "$kl_base" ]; then
            kb=(--kl-divergence-base "$kl_base" --kl-divergence)
            # without cache-aware routing the cache contents must not change the output: plain, elastic, a smaller cache
            kld_run balanced-noaware          --moe-preset balanced --moe-cache-aware 0 ${bal_mib:+--nvme-cache-mib $bal_mib} "${kb[@]}"
            kld_run balanced-noaware-elastic  --moe-preset balanced --moe-cache-aware 0 ${bal_mib:+--nvme-cache-mib $bal_mib} --moe-elastic-cache "${kb[@]}"
            [ -n "$bal_mib" ] && kld_run balanced-noaware-small --moe-preset balanced --moe-cache-aware 0 --nvme-cache-mib $((bal_mib - 1024)) "${kb[@]}"
            kld_run balanced                  --moe-preset balanced ${bal_mib:+--nvme-cache-mib $bal_mib} "${kb[@]}"
            kld_run balanced-elastic          --moe-preset balanced ${bal_mib:+--nvme-cache-mib $bal_mib} --moe-elastic-cache "${kb[@]}"
            kld_table balanced-noaware balanced-noaware-elastic balanced-noaware-small balanced balanced-elastic || true
        else
            echo "    reference run failed, see $out.kld-ref.log"; tail -n 5 "$out.kld-ref.log" | sed 's/^/    /'
        fi
        rm -f "$kl_base"
    fi
    ;;
cache)
    # rev 21-23: the expert cache and cache-aware routing (--moe-cache-aware, balanced keeps 3 since rev 22). Rows: the
    # presets with their routing recorded and with/without cache-aware routing; then the KL divergence of the presets and
    # variants against the full model (all 10 experts) on a fixed text, and the routing replayed through other cache
    # policies. ~45 min.
    # FN_CACHE_PARTS="rows kld sim" (default): "kld sim" alone reuses the cache sizes and traces of the newest earlier run
    parts=" ${FN_CACHE_PARTS:-rows kld sim} "
    printf 'label\trun\tpp_tok_s\tpp_n\ttg_tok_s\ttg_n\n' > "$out"
    export GGML_SCHED_TIMING=128
    if [[ $parts == *" rows "* ]]; then
        # since rev 22 balanced keeps 3 experts per token and uses its 4th to 6th only if they are cached
        LLAMA_MOE_CACHE_TRACE="$out.balanced-default.trace" server_run "balanced-default" --nvme-mode on --moe-preset balanced
        server_run "balanced-noaware" --nvme-mode on --moe-preset balanced --moe-cache-aware 0
        server_run "fast" --nvme-mode on --moe-preset fast
        LLAMA_MOE_CACHE_TRACE="$out.quality.trace" server_run "quality" --nvme-mode on --moe-preset quality
        server_run "quality-aware4" --nvme-mode on --moe-preset quality --moe-cache-aware 4
        server_run "quality-aware5" --nvme-mode on --moe-preset quality --moe-cache-aware 5
    fi
    bal_mib=$(cache_mib_of balanced-default)
    q_mib=$(cache_mib_of quality)
    # more cache, only while the previous row left room: each step needs its extra MiB on top of the watchdog's limit
    # (FN_MIN_FREE_MIB, 700) and a margin (FN_CACHE_MARGIN_MIB, 400) below the previous row's lowest MemAvailable
    if [[ $parts == *" rows "* ]] && [ -n "$bal_mib" ]; then
        prev=balanced-default prev_extra=0
        # rev 21: no room (balanced's lowest MemAvailable 1,308 MiB), so off unless FN_CACHE_EXTRA_MIB="512 ..." is set
        for extra in ${FN_CACHE_EXTRA_MIB-}; do
            low=$(lowest_mem_of "$prev")
            need=$(( extra - prev_extra + ${FN_MIN_FREE_MIB:-700} + ${FN_CACHE_MARGIN_MIB:-400} ))
            if [ -z "$low" ] || [ "$low" -lt "$need" ]; then
                echo "# balanced-cache+$extra: skipped: the lowest MemAvailable during $prev was ${low:-unknown} MiB, this step needs $need"
                break
            fi
            server_run "balanced-cache+$extra" --nvme-mode on --moe-preset balanced --nvme-cache-mib $((bal_mib + extra))
            grep -q "^balanced-cache+$extra.*FAILED" "$out" && break
            prev=balanced-cache+$extra prev_extra=$extra
        done
    fi
    # KL divergence against the full model; the cache-aware runs use the cache size of their server row, since how
    # much they skip depends on it (llama-perplexity's small context would otherwise give them a bigger cache)
    if [[ $parts == *" kld "* ]] && [ -x "$here/llama-perplexity" ]; then
        echo "# KL divergence, ${FN_KLD_CHUNKS:-2} x ${FN_KLD_CTX:-512} tokens of fn-kld-text.txt (rev 22's README, frozen) decoded one at a time (second half of each chunk scored)"
        kl_base="$out.kld-ref.bin"
        kld_run ref --moe-preset balanced --moe-dynamic-k off --moe-cache-aware 0 --kl-divergence-base "$kl_base"
        if [ -s "$kl_base" ]; then
            kb=(--kl-divergence-base "$kl_base" --kl-divergence)
            # rev 21: the full model against itself gave 0.000 (same top token 99.8%); FN_KLD_NOISE=1 repeats it
            [ -n "${FN_KLD_NOISE:-}" ] && kld_run ref-again --moe-preset balanced --moe-dynamic-k off --moe-cache-aware 0 "${kb[@]}"
            # since rev 23 the kept experts keep their full-model weights; "-renorm" (FLASHNEXT_DYN_K_RENORM=1) is rev 22's
            # weighting. The text is rev 22's, so balanced-renorm should repeat rev 22's 0.459 and balanced its 0.295.
            # Cache-aware runs use the cache size of their server row (how much they skip depends on it)
            kld_run fast                 --moe-preset fast "${kb[@]}"
            kld_run balanced-noaware     --moe-preset balanced --moe-cache-aware 0 "${kb[@]}"
            kld_run balanced             --moe-preset balanced ${bal_mib:+--nvme-cache-mib $bal_mib} "${kb[@]}"
            kld_run balanced-renorm      FLASHNEXT_DYN_K_RENORM=1 --moe-preset balanced ${bal_mib:+--nvme-cache-mib $bal_mib} "${kb[@]}"
            kld_run quality              --moe-preset quality "${kb[@]}"
            kld_run quality-aware4       --moe-preset quality --moe-cache-aware 4 ${q_mib:+--nvme-cache-mib $q_mib} "${kb[@]}"
            kld_run quality-aware5       --moe-preset quality --moe-cache-aware 5 ${q_mib:+--nvme-cache-mib $q_mib} "${kb[@]}"
            kld_table ref-again fast balanced-noaware balanced balanced-renorm quality quality-aware4 quality-aware5 || true
        else
            echo "    reference run failed, see $out.kld-ref.log"; tail -n 5 "$out.kld-ref.log" | sed 's/^/    /'
        fi
        rm -f "$kl_base"
    fi
    if [[ $parts == *" sim "* ]]; then run_sim balanced-default quality; fi
    ;;
dense)
    # regular mode. a quantized V cache needs flash attention, so the sweep is split
    fn_wait_mem > /dev/null
    {
        "$here/llama-bench" -m "$model" -ngl 999 -p 512 -n "$n_gen" -r 2 -o md -fa 0 -ub 512 -ctk f16 -ctv f16 || true
        "$here/llama-bench" -m "$model" -ngl 999 -p 2048 -n "$n_gen" -r 2 -o md -fa 1 -ub 512,1024,2048 -ctk f16,q8_0 -ctv f16,q8_0 || true
    } 2>&1 | tee "$out"
    ;;
clock)
    # quick A/B, ~6 min: Flash-Next balanced under the governor, then with the GPU clock fixed (FN_GPU_FIXED_MHZ, 2000)
    export GGML_SCHED_TIMING=128
    server_run "balanced-governor" --nvme-mode on --moe-preset balanced
    gpu_fixed_row "balanced-gpu-fixed" "${FN_GPU_FIXED_MHZ:-2000}" --nvme-mode on --moe-preset balanced
    ;;
clock-dense)
    # VRAM-resident model (Inkling, 27B) under the governor, then at a fixed clock (FN_GPU_FIXED_MHZ, 2000)
    bench_clock() { # label
        local gpu_pid
        rm -f "$out.$1.gpu"
        fn_gpu_sample "$out.$1.gpu" > /dev/null 2>&1 &
        gpu_pid=$!
        sampler_pid=$gpu_pid
        fn_wait_mem > /dev/null
        "$here/llama-bench" -m "$model" -ngl 999 -fa 1 -p 512 -n 128 -r 3 -o md 2>/dev/null | grep -E "pp512|tg128" | sed "s/^/$1  /" | tee -a "$out" || true
        kill $gpu_pid 2>/dev/null || true; wait $gpu_pid 2>/dev/null || true; sampler_pid=
        echo "    $(fn_gpu_summary "$out.$1.gpu")" | tee -a "$out"
    }
    bench_clock "governor  "
    mhz=${FN_GPU_FIXED_MHZ:-2000}
    if fn_gpu_fix "$mhz"; then
        fixed_gpu=1
        echo "# GPU clock fixed at $mhz MHz through cyan-skillfish-governor (D-Bus)"
        bench_clock "fixed-$mhz"
        fn_gpu_unfix
        fixed_gpu=
        echo "# GPU clock back to the governor"
    else
        echo "# fixed clock skipped: could not fix the GPU clock (needs cyan-skillfish-governor-smu with dbus.enabled = true)"
    fi
    ;;
dense-quick)
    # regression check with the defaults only (the ub / flash attention / KV sweep is the "dense" mode)
    fn_wait_mem > /dev/null
    "$here/llama-bench" -m "$model" -ngl 999 -p 512 -n "$n_gen" -r 3 -o md 2>&1 | tee "$out"
    ;;
dmmv)
    # rows per mat-vec workgroup and the workgroup size (GGML_VK_RM_*, GGML_VK_DMMV_WG; defaults on RDNA1:
    # K-quants 2 rows, i-quants 4, legacy quants 1, one subgroup per workgroup). decode only, 3 repetitions
    dm_row() {
        local label=$1; shift
        fn_wait_mem > /dev/null
        local r
        r=$(env "$@" "$here/llama-bench" -m "$model" -ngl 999 -fa 1 -p 0 -n "$n_gen" -r 3 -o md 2>/dev/null | grep -E "tg[0-9]+" | awk -F'|' '{print $(NF-1)}')
        echo -e "$label\t${r:-FAILED}" | tee -a "$out"
    }
    echo -e "config\ttg t/s" | tee "$out"
    for pass in 1 2; do
        dm_row "default"            X=1
        dm_row "wg-large"           GGML_VK_DMMV_WG=large
        dm_row "kq-1"               GGML_VK_RM_KQ=1 GGML_VK_RM_IQ=4
        dm_row "kq-4"               GGML_VK_RM_KQ=4 GGML_VK_RM_IQ=4
        dm_row "iq-2"               GGML_VK_RM_IQ=2
        dm_row "iq-8"               GGML_VK_RM_IQ=8
        dm_row "stdq-2"             GGML_VK_RM_STDQ=2
        dm_row "kq-4,iq-8,stdq-2"   GGML_VK_RM_KQ=4 GGML_VK_RM_IQ=8 GGML_VK_RM_STDQ=2
        dm_row "large,kq-1,iq-2"    GGML_VK_DMMV_WG=large GGML_VK_RM_KQ=1 GGML_VK_RM_IQ=2
    done
    ;;
quality)
    text=${3:?text file for perplexity}
    for preset in fast balanced quality; do
        echo "== $preset" | tee -a "$out"
        fn_wait_mem > /dev/null
        "$here/llama-perplexity" -m "$model" -f "$text" -c 2048 --chunks ${FN_BENCH_CHUNKS:-40} \
            --nvme-mode on --moe-preset "$preset" 2>&1 | grep -E "Final estimate|flashnext" | tee -a "$out"
    done
    ;;
*)  echo "unknown mode $mode"; exit 2 ;;
esac
echo "results: $out"
