#!/usr/bin/env bash
# fn-pred-calibrate.sh - fit the read-ahead predictor (rev 30, --moe-predictor) for a model, once (~25 min)
#
#   ./fn-pred-calibrate.sh [MODEL.gguf]
#
# 1. llama-server runs the model in NVMe mode (balanced) with FLASHNEXT_PRED_DUMP: every layer's MoE input of
#    FN_PRED_PROMPTS (40) chat replies of FN_PRED_TOKENS (300) tokens each goes to a dump (~3 GB)
# 2. fn-pred-fit.py fits the predictor (needs numpy: sudo pacman -S python-numpy, and blas-openblas, or the fit takes hours) and writes it to
#    ~/.cache/llama.cpp-bc250/<model>.fnpred, where --moe-predictor auto finds it. It prints how often the guesses
#    hit, for the next layer's router and the fitted predictor; the file is written only if it is not worse.
# 3. The dump is deleted (FN_PRED_KEEP=1 keeps it in ~/.cache/llama.cpp-bc250/pred-dump).
# Without MODEL it looks for Flash-Next under ~/.cache/huggingface/hub and the usual model folders.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
. "$here/fn-common.sh"
fn_protect
fn_watchdog "$here" "$here/fn-pred-calibrate.watchdog"

model=${1:-$(fn_find_model '*Flash-Next*.gguf')}
[ -n "$model" ] && [ -f "$model" ] || { echo "no model given or found"; exit 1; }
python3 -c 'import numpy' 2>/dev/null || { echo "fn-pred-fit.py needs numpy: sudo pacman -S python-numpy (or pip install --user numpy)"; exit 1; }

cache=${XDG_CACHE_HOME:-$HOME/.cache}/llama.cpp-bc250
base=$(basename "$model"); base=$(echo "$base" | sed -E 's/(-[0-9]{5}-of-[0-9]{5})?\.gguf$//')
outfile=${FN_PRED_OUT:-$cache/$base.fnpred}
dump=${FN_PRED_DUMP_DIR:-$cache/pred-dump}
mkdir -p "$cache"; rm -rf "$dump"; mkdir -p "$dump"
port=${FN_PRED_PORT:-8398}
while curl -s "localhost:$port/health" > /dev/null 2>&1; do port=$((port + 1)); done
log="$here/fn-pred-calibrate-$(date +%Y%m%d-%H%M%S).log"
echo "model:  $model"
echo "dump:   $dump"
echo "output: $outfile"
echo "log:    $log"

FLASHNEXT_PRED_DUMP=$dump LLAMA_ARG_MOE_MIRROR=${LLAMA_ARG_MOE_MIRROR:-auto} \
    "$here/llama-server" -m "$model" --port "$port" --no-webui -np 1 -lv 4 --nvme-mode on --moe-preset "${FN_PRED_PRESET:-balanced}" \
    ${FN_PRED_SERVER_ARGS:-} > "$log.server" 2>&1 &
pid=$!
trap 'kill $pid 2>/dev/null || true' EXIT
printf "starting llama-server (loading the model takes a minute or two) "
t_start=$(date +%s); ready=0
for i in $(seq 1 900); do
    if curl -s "localhost:$port/health" 2>/dev/null | grep -q ok; then ready=1; break; fi
    kill -0 $pid 2>/dev/null || { echo; echo "llama-server exited:"; tail -n 8 "$log.server"; exit 1; }
    [ $((i % 10)) -eq 0 ] && printf "."
    sleep 1
done
echo
[ "$ready" = 1 ] || { echo "llama-server did not get ready in 15 minutes:"; tail -n 8 "$log.server"; exit 1; }
echo "ready after $(( $(date +%s) - t_start )) s; $(grep -m1 -o 'flashnext: preset [^,]*' "$log.server" || true)"
grep -h "predictor dump" "$log.server" | sed 's/^.*llama_moe_cache: /  /' || true
echo "sending ${FN_PRED_PROMPTS:-40} chat requests of ${FN_PRED_TOKENS:-300} tokens; one line per finished reply (~30-60 s each)"

# varied requests: the predictor is fitted on what the model computes for them
python3 - "$port" "${FN_PRED_PROMPTS:-40}" "${FN_PRED_TOKENS:-300}" <<'PY' | tee "$log" || true
import json, sys, time, urllib.request
port, n_prompts, n_tok = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
prompts = [
    "Explain how a heat pump works, and when it is cheaper to run than a gas boiler.",
    "Write a Python function that merges overlapping intervals, with tests.",
    "Summarize the causes of the First World War in a few paragraphs.",
    "What is the difference between TCP and UDP? Give examples of protocols built on each.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Solve: a train leaves at 14:05 at 80 km/h, another at 14:35 at 110 km/h on the same track. When does the second catch up?",
    "Kako deluje sončna elektrarna in koliko energije lahko pričakujem pozimi v Sloveniji?",
    "Review this C code for bugs: int *f(int n){int a[n]; for(int i=0;i<=n;i++)a[i]=i; return a;}",
    "Plan a three-day hiking trip in the Julian Alps for a beginner, with a packing list.",
    "Explain the attention mechanism in transformers to a software engineer.",
    "Write a SQL query that finds the top 3 customers by revenue per month, and explain it.",
    "What are the pros and cons of electric cars for someone who drives 60 km a day?",
    "Translate into German and French: 'The meeting is moved to Thursday because the room is booked.'",
    "Derive the formula for the sum of a geometric series and give two applications.",
    "Write a bash script that backs up a folder to a USB drive only if the drive is mounted.",
    "Describe the life cycle of a star like the Sun.",
    "Give me a recipe for a vegetarian lasagna for six people.",
    "How do I debug a memory leak in a long-running C++ service on Linux?",
    "Write a polite email declining a job offer while keeping the door open.",
    "Explain the rules of chess castling and en passant with examples.",
    "What happened during the 2008 financial crisis, and why did it spread worldwide?",
    "Write a Rust program that counts word frequencies in a file.",
    "Compare PID control and model predictive control for a heating system.",
    "Write a haiku sequence about autumn in the mountains, then explain the imagery.",
    "How does a lithium-ion battery age, and how should I charge an e-scooter to make it last?",
    "Explain public-key cryptography and how TLS uses it.",
    "Write a JavaScript debounce function and explain when to use it versus throttle.",
    "What are good strategies to learn a new language as an adult?",
    "Explain how vaccines train the immune system.",
    "Design a database schema for a small library with loans, members and reservations.",
    "Describe how a CPU pipeline handles branch mispredictions.",
    "Write a limerick about a cat who learned to program, then a serious poem about the same cat.",
]
t0 = time.time(); total = 0
for i in range(n_prompts):
    p = prompts[i % len(prompts)]
    body = json.dumps({"messages": [{"role": "user", "content": p}], "max_tokens": n_tok, "temperature": 0.7,
                       "seed": i + 1, "cache_prompt": False, "ignore_eos": True}).encode()
    req = urllib.request.Request("http://localhost:%d/v1/chat/completions" % port, data=body, headers={"Content-Type": "application/json"})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=1200))
        t = r["timings"]; total += t["predicted_n"] + t["prompt_n"]
        print("  %2d/%d: %d prompt + %d generated tokens, %.2f tok/s (%.0f s so far)" % (
            i + 1, n_prompts, t["prompt_n"], t["predicted_n"], t["predicted_per_second"], time.time() - t0), flush=True)
    except Exception as e:
        print("  %2d/%d: failed: %s" % (i + 1, n_prompts, e), flush=True)
print("%d tokens in %.0f s" % (total, time.time() - t0))
PY

# a clean exit closes the dump
kill -TERM $pid 2>/dev/null || true
for _ in $(seq 1 60); do kill -0 $pid 2>/dev/null || break; sleep 1; done
kill -0 $pid 2>/dev/null && kill -KILL $pid 2>/dev/null || true
trap - EXIT
grep -h "predictor dump: [0-9.]* MiB" "$log.server" 2>/dev/null | sed 's/^.*llama_moe_cache: /  /' | tee -a "$log" || true

echo "fitting (a few minutes)..." | tee -a "$log"
name=$(grep -m1 -oE "NVMe mode for [^(]*" "$log.server" | sed 's/NVMe mode for //; s/ *$//' || true)
python3 "$here/fn-pred-fit.py" "$dump" --out "$outfile" --name "${name:-$base}" 2>&1 | tee -a "$log" || true
if [ "${FN_PRED_KEEP:-0}" != 1 ]; then rm -rf "$dump"; fi
if [ -f "$outfile" ]; then
    echo "done: llama-server ... --moe-predictor auto (or --moe-predictor $outfile)" | tee -a "$log"
else
    echo "no predictor written (see above)" | tee -a "$log"
    exit 1
fi
