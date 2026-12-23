# llama.cpp-bc250 — technical notes

The full reference for the options, how each part works, and the board measurements of
every revision. The project page is [https://hojnikb.github.io/llama.cpp-bc250/](https://hojnikb.github.io/llama.cpp-bc250/); the sources are at [https://github.com/hojnikb/llama.cpp-bc250](https://github.com/hojnikb/llama.cpp-bc250).

Rev 42 applies to llama.cpp **b13666** (24dd489); `patches/BASE` names the release. Rev 35 was built on b13358 (08c00f2), revisions 31–34 were built on
b13235 (6790357), revisions 27–30 on b13190 (e43fe3b), revisions 1–26 on b13019 (7f6ead1). The build is called *flashnext* in the logs.

A llama.cpp build with three main additions, made to sit in Unsloth Studio's custom
llama.cpp folder:

1. **NVMe mode** for MoE models that do not fit the GPU: every layer runs on the
   GPU, the routed experts stay in the GGUF on disk and stream through a GPU
   expert cache (upstream's `llama_moe_cache`, fed by a new I/O engine).
2. **Speed/quality presets** `fast`, `balanced`, `quality` for Qwen3.8
   Flash-Next (and any other MoE model in NVMe mode).
3. **Dynamic K**: per token, the experts are kept until their router weight
   reaches a share of the model's own top-K weight.

For every other model it is a regular llama.cpp build: Studio's own offload,
context, batch and speculative settings are used as given.

Built for Vulkan (RADV, gfx1013), Zen 2 (AVX2/FMA, `-mtune=znver2`). Needs glibc
2.38 or later (CachyOS, Arch, Fedora 39+, Ubuntu 24.04+).

## Install in Unsloth Studio

    git clone https://github.com/hojnikb/llama.cpp-bc250 && cd llama.cpp-bc250
    ./build.sh                       # or unpack a release: tar xzf llama.cpp-bc250-*.tar.gz -C ~/
    # Studio → Settings → llama.cpp → custom folder: ~/…/dist/llama.cpp-bc250
    # or: export UNSLOTH_LLAMA_CPP_PATH=~/…/dist/llama.cpp-bc250

Studio reads the build number (13358) and the flags from `--help`, and shows live
prefill/decode speed as with stock llama.cpp.

## Choosing the mode and preset from Studio

Put the flags in the model's extra llama-server arguments, each flag and value as
separate entries (Studio refuses `--flag=value`):

| extra args | effect |
|---|---|
| *(none)* | `--nvme-mode auto` + `balanced`: Flash-Next (too big for VRAM) streams from NVMe, everything else runs normally |
| `--moe-preset fast` | Flash-Next: 3 experts/token, 32k context, thinking capped at 512 tokens |
| `--moe-preset balanced` | 3..6 experts/token until 60% of the router mass, the 4th to 6th only if already in the GPU cache (rev 22), substitution routing B = 1 (rev 30), 32k context, thinking cap 1024 |
| `--moe-preset quality` | 4..8 experts/token until 80% of the router mass, substitution routing B = 1 (rev 30), 64k context, no thinking cap |
| `--moe-preset quality-exact` | rev 30: quality without substitution routing (the router's own experts), alias `exact` |
| `--moe-read-ahead N` | preset: balanced 2, others 0 | rev 30: experts of the next layer read ahead per layer while decoding. Env `LLAMA_ARG_MOE_READ_AHEAD`, `FLASHNEXT_PREFETCH_K` |
| `-ctk`/`-ctv` | q8_0 in NVMe mode (rev 30) | the KV cache type; NVMe mode uses q8_0 with flash attention unless one is given (`FLASHNEXT_KV_Q8=0` keeps F16) |
| `--moe-preset quality --moe-cache-aware 4` | quality, but the 5th to 8th expert only if already in the GPU cache: rev 22 measured ~166 vs 227 ms per token and a KL divergence of 0.17 (quality 0.10, balanced 0.30) |
| `--nvme-mode off` | stock llama.cpp behaviour, even for a model that does not fit |
| `--nvme-mode on` | NVMe mode even for a MoE model that would fit (useful to keep VRAM free) |
| `--nvme-mode auto` (default) | regular mode when the weights and the KV cache of the context fit with 1.5 GiB to spare; rev 35 counts a sliding-window layer's KV as its window plus a ubatch and a looped layer once per pass. If only the weights fit (with 8k tokens), it stays in regular mode with a q8_0 KV cache (unless `-ctk`/`-ctv` were given) or, failing that, with the largest context that fits. Otherwise NVMe mode |

The same settings work as environment variables (`LLAMA_ARG_NVME_MODE`,
`LLAMA_ARG_MOE_PRESET`, `LLAMA_ARG_MOE_DYNAMIC_K`, ...), which apply to every
model Studio launches.

### Fine-tuning flags

| flag | default | meaning |
|---|---|---|
| `--moe-dynamic-k MIN:MAX[:MASS]` | from preset | experts/token, overrides the preset. `3:3` = fixed 3. `off` = the model's own K. Works in regular mode too. Since rev 23 the kept experts keep their full-model weights (`FLASHNEXT_DYN_K_RENORM=1`: scaled up to sum 1, as before) |
| `--moe-elastic-cache` / `--no-moe-elastic-cache` | on (rev 27) | the GPU expert cache gives memory back to the system while MemAvailable is below 768 MiB, and takes it again when there is room (rev 24, Vulkan sparse buffers). Same output as the plain cache, no measurable speed cost (rev 24). Without sparse-buffer support it keeps its size |
| `--moe-cache-extra MiB` | 0 | experimental, not recommended: how far above its planned size the elastic cache may grow while memory is free. Rev 25–26 board runs: +0–3% speed, and free memory fell to 753–770 MiB when a prompt needed the memory back |
| `--moe-overlap` / `--no-moe-overlap` | on (rev 26) | records the next GPU submission while the expert cache reads that layer's experts from disk, and submits it once they are uploaded (rev 25). Same output. `FLASHNEXT_OVERLAP=0` also turns it off |
| `--moe-mirror auto\|off\|DIR` | auto (rev 29.2) | auto: copies on mounted USB drives in `<drive>/models`, its subfolders or the drive's top folder, matched by file name and size (`FLASHNEXT_MIRROR_AUTO_ROOTS=dir:dir` adds other folders as drives); the mirror threads start only if a copy is usable. Rev 28, experimental: DIR holds copies of the model's GGUF files (same names) on another drive, e.g. an NVMe SSD in a USB 3 enclosure. Extra I/O threads read the experts from the copies at the same time as the main drive. Each copy is checked first (size, first MiB, 15 samples); a copy that differs is not used. Env `LLAMA_ARG_MOE_MIRROR` or `FLASHNEXT_MIRROR` |
| `--moe-mirror-threads N` | 2 | threads reading the copies (`FLASHNEXT_MIRROR_THREADS`). They leave the last `FLASHNEXT_MIRROR_TAIL` (2) chunks of each batch to the main drive's threads |
| `--gpu-boost MHZ` | 2000 in NVMe mode (rev 27); `0` = off | while ubatches run, asks cyan-skillfish-governor for its performance mode at MHZ over D-Bus (needs `dbus.enabled = true`), and gives the clock back 3 s after the last one (`FLASHNEXT_GPU_BOOST_HOLD_MS`). Leaves the governor alone if performance mode is already on, and stays off where the governor does not answer. Rev 26 under the governor: balanced 6.95 / 9.24 / 8.13 tok/s with it, 5.41 / 6.82 / 5.74 without (pinned 2000 MHz: 6.86 / 8.97 / 7.99). Env `LLAMA_ARG_GPU_BOOST` (Unsloth Studio) or `FLASHNEXT_GPU_BOOST` |
| `--nvme-spec` | off | keeps speculative decoding in NVMe mode (rev 25): `--spec-type draft-mtp` with a GGUF that has an MTP head (Qwen4-35B-A3B; the ISTA-DASLab Flash-Next GGUF has none), `--spec-type ngram-mod`, or a draft model. Without it NVMe mode turns speculative decoding off |
| `--moe-cache-aware N` | from preset (balanced 3, others 0) | while decoding, an expert after a token's first N that is not in the GPU expert cache is not read from disk; its output is left out. 0 = off |
| `--moe-route-bias B` | preset: balanced and quality 1 (rev 30), fast and quality-exact 0; NemoChonk: fast 1 (rev 40.1), quality 0.5 with experts under 3.5 bits (rev 41.3) | rev 29: substitution cache-aware routing while decoding. The router's top 16 candidates score log(weight) + B if cached or read ahead, log(weight) otherwise; the best keep their places, so an uncached kept expert gives its place to a cached candidate with at least e^-B of its weight, which gets its own weight. Single-token ubatches only. Env `LLAMA_ARG_MOE_ROUTE_BIAS` or `FLASHNEXT_ROUTE_BIAS`; `FLASHNEXT_ROUTE_CAND` (16) candidates, `FLASHNEXT_ROUTE_RENORM=1` scales the weights back to their sum |
| `--moe-route-bias-mtp B` | 0 (off) | rev 29: the same in the MTP draft context only (`--nvme-spec --spec-type draft-mtp`); the target verifies the drafts with exact routing, so the output does not change. `FLASHNEXT_ROUTE_BIAS_MTP` |
| `--moe-route-cap F` | 0 (no cap) | rev 32, experimental: substitution routing displaces at most a share F of a token's kept router weight per layer (the weakest kept experts go first, so it stops at the first pair over the cap). `FLASHNEXT_ROUTE_CAP` |
| `--moe-route-protect N` | 0 | rev 32, experimental: the router's top N experts are never displaced. `FLASHNEXT_ROUTE_PROTECT`. The exit log counts the pairs stopped by the cap or the protection |
| `--moe-gpu-replay on` | off | rev 32 experiment: Vulkan command buffer replay, see "Rev 32" below. `GGML_VK_REPLAY=1` does the same; `GGML_VK_REPLAY_MAX` (160) captured graphs at most, `GGML_VK_REPLAY_DEBUG=1` logs why a capture was dropped. Board: −3% (rev 32.1), −4.5% with the CPU boost (rev 34) |
| `--moe-cpu-boost on\|off` | on (rev 34) | a utilization clamp (uclamp.min 1024) on the launcher's thread, inherited by every thread created after it: schedutil clocks the CPU up while they run. `FLASHNEXT_CPU_BOOST=0` turns it off. Needs CONFIG_UCLAMP_TASK. Board: balanced −11% ms per token, quality −4.5% |
| `--moe-warm idle\|on\|save\|off` | idle (rev 41.5; before: save) | the hot list `~/.cache/llama.cpp-bc250/<model>.hot` (layer, expert, CRF of the cached experts), written every minute or so of decoding and at exit; `idle` reads it back while llama-server has no request, `on` when the context is created. `FLASHNEXT_WARM`, `FLASHNEXT_HOT_LIST`. Board: the first reply 8.5 → 14.0 tok/s, load +15.5 s (6.6 GiB at 430 MiB/s) |
| `--moe-prompt-room auto\|on\|off` | auto (rev 41) | free the prompt-only compute buffers after each prompt and let the elastic cache use them while decoding. Auto = on for NemoChonk with the elastic cache on shared memory. Board: 16–31% less time a token |
| `--moe-layer-major N` | auto (rev 41.2): 1 for NemoChonk with the prompt room, else 0 | rev 34: layer-major prompts with windows of N layers (qwen4exp, qwen35/qwen35moe, nemochonk since rev 41). `FLASHNEXT_LAYER_MAJOR`. Board (Flash-Next): N = 1 made a 9,500-token prompt 35–49% faster; N = 2 ran out of memory (two layers of expert copies kept) |
| `--moe-mtp auto\|FILE` | off | rev 34 experiment: MTP drafting with an MTP-only GGUF as the draft model, resident on the GPU, sized out of the expert cache; `auto` searches the Hugging Face cache, the model's folder, `~/models` and `<USB drive>/models`. Board (rev 35): slower, 103 vs 66 ms/token balanced and 360 vs 210 quality-exact at 60% / 90% acceptance; leave it off |
| `FLASHNEXT_AUX=0` | (1) | rev 33/34: the per-layer readbacks one by one, as before (for comparison) |
| `--moe-io-threads N` | 0 (auto) | threads that read missed experts into pinned memory. `-1` = upstream's direct uploads (for A/B tests) |
| `--nvme-cache-mib N` | -1 (auto) | GPU expert cache. Auto = free VRAM − weights on the GPU − KV cache − 2.5 GiB |
| `--nvme-ctx-cap N` | from preset | largest context in NVMe mode, 0 = no cap. Without it (rev 35), a `-c` above 65536 is honored past the preset's cap: the expert cache gives up the room for the extra KV cache and buffers, down to `FLASHNEXT_MIN_CACHE_MIB` (3072); below that the context is lowered to the largest that keeps it. 65536 is Studio's Auto context on unified memory, which keeps the preset's cap |
| `FLASHNEXT_TEST_FREE_MIB` | (unset) | test hook: pretend this much device memory is free, to check the mode decision off the board |
| `FLASHNEXT_TEST_HOST_MIB` | (unset) | test hook: pretend the host has this much available (MemAvailable) |
| `--moe-vision on\|off` | on (rev 36) | `off` drops the vision projector (`--mmproj`) at argument time, so its ~1.1 GiB (Flash-Next) goes to the expert cache. `LLAMA_ARG_MOE_VISION`. With it on, the projector's file size + 288 MiB is counted in the memory sizing |
| `FLASHNEXT_CTX_CHECKPOINTS=N` | 2 (rev 36) | context checkpoints on shared memory. Rev 36 lowers a given `--ctx-checkpoints` (Studio passes 9) to 2 in both modes |
| `FLASHNEXT_LM_SKIP=0` | (1) | layer-major: copy every used expert in each window graph instead of skipping those the copy already holds (a check) |
| `--nvme-ubatch N` | 2048; NemoChonk 1024 above 32k (layer-major); without layer-major 4096 up to 64k (rev 41: 2048 if the cache would start under 2 GiB) (rev 32: also quality and quality-exact; 1024 there with an F16 KV above 32k) | prompt batch in NVMe mode (Studio's `-ub` is ignored there). ≤ 32 goes through the expert cache; larger batches read each used expert once per batch. Measured on ~1400-token prompts with O_DIRECT: 67–69 tok/s at 2048, 47–48 at 1024 (mapping: 36–37 at 1024, 25–26 at 512, 7–13 at 128). Until rev 31 quality kept 1024 for its 64k F16 KV cache; the q8_0 KV (rev 30) frees ~800 MiB there. Above 2048 × 32k tokens the memory reserve grows by the F16 attention mask (rev 32) |
| `--moe-io-mode mmap\|pread\|direct` | direct in NVMe mode | how missed experts are read: `O_DIRECT` through a bounce buffer (default since rev 6: measured 730 MiB/s vs 537 for the mapping, +12% decode and +30–45% prompt; bypasses the page cache, which on the BC-250 shares the same 16 GB with the GPU), copied from the mapped file, or `pread` (466 MiB/s). If a direct read fails, that read falls back to the mapping. `FLASHNEXT_IO_CHUNK_KIB` (default 256) sets the read size per thread |

Thinking cap: the preset's cap applies only when Studio did not set a reasoning
budget; a per-chat thinking budget in Studio still wins.

## What NVMe mode sets

Studio plans an oversized model with partial offload (`-ngl`, `--fit`, `-ot`,
`--n-cpu-moe`). In NVMe mode the build replaces that plan:

- all layers on the GPU, routed experts (`ffn_*_exps`) in the memory-mapped GGUF
- `--load-mode mmap` and no read-ahead of the whole file at load (a 65 GiB file
  would otherwise be read through once before the first token)
- `--fit off`, expert cache sized from the free VRAM. The input embeddings
  (`token_embd`, and Flash-Next's 30 GiB per-layer embedding table) stay in the
  mapped file and are read on the CPU, so they do not count against VRAM
- prompt batch 2048 tokens (until rev 31 1024 for quality; `--nvme-ubatch` to change it)
- no warm-up run, no speculative decoding (a draft would stream the experts of
  more tokens per step)
- context capped by the preset

The log says what was decided, for example:

    flashnext: NVMe mode for Qwen3.8 Flash Next (qwen35moe): 64.9 GiB weights, 62.0 GiB routed experts streamed from disk, <free> GiB free on 1 device(s)
    flashnext: preset balanced: experts/token 3..6 @ 0.60 (model 10), batch 2048/16, ctx 32768, expert cache <auto> MiB, thinking cap 1024

## How it works

**Dynamic K** (`src/llama-graph.cpp`, `build_moe_ffn`): after the router picks
the model's top-K, the experts are kept in order while the router weight in front
of them is below MASS × (weight of the top-K), at least MIN, at most MAX. Slots
past MAX are not computed at all; dropped slots in between point at the token's
top-1 expert with weight 0, so they need no extra expert data, and the weights are
renormalized. All in the graph (cumsum/step), on any backend. Checked: `1:8:0.0`
equals `1:1`, `1:8:1.0` equals the full model.

**I/O engine** (`src/llama-moe-cache.cpp`): upstream uploads each missed expert
straight from the mapped file. On Vulkan an upload from unpinned memory is a
submit-and-wait with a single-threaded copy that page-faults the file in 4 KiB
steps. flashnext instead collects a layer's misses, issues `madvise(WILLNEED)`
over all of them at once (deep NVMe queue), copies them with a thread pool into
a pinned staging buffer, and queues the uploads from there in one go. Results are
bit-identical to the upstream path.

Prompt batches above 32 tokens skip the cache's LRU and upload every used
expert once per batch; those uploads go through the same staged path.

**Next-layer expert prediction** (rev 12, `src/llama-graph.cpp` and
`src/llama-moe-cache.cpp`): while decoding, each MoE layer also applies the
router of the *next* layer to its own expert input and takes the top 8. The
cache reads those ids together with the layer's own selection (same GPU sync), and
for the predicted experts it does not hold it asks the kernel to read their file
ranges into the page cache (`posix_fadvise(WILLNEED)`, asynchronous). That read
runs while the GPU finishes this layer and the next layer's attention; when the
next layer misses one of them, it is copied from memory instead of read from
disk, and the range is dropped from the page cache again. A wrong guess costs one
read-ahead. Decode time was half disk reads (~2.3–3.5 ms per layer) and half CPU
work per layer, and this overlaps the two. Same output with and without.

Measured in rev 12 with 8 predicted experts per layer: balanced decode fell from
5.0 to 2.6–2.75 tok/s. The board's NVMe reads ~700 MiB/s and is already the
limit, and each predicted expert that is not in the cache is one more 1.6 MiB
read, most of them for experts the next layer does not pick. So since rev 13 it
is **off by default**; `FLASHNEXT_PREFETCH_K=N` turns it on with the top N
predictions.

Rev 13 measured 1 and 3 guesses (balanced, three requests each): 3.75 / 4.44 /
3.71 and 3.61 / 4.32 / 3.65 tok/s against 3.81 / 4.88 / 3.99 without. One guess
was right for a third of the misses, three for half, and still each was slower:
the disk time per layer went *up* (2.38 → 2.50 → 2.64 ms) although those misses
came from memory, and computing the guesses cost ~9 ms per token. The page-cache
route did not overlap the reads with the GPU work the way it should have.

So rev 14 reads the guesses itself: two threads read the predicted experts with
O_DIRECT into their own 32 MiB buffer right after a layer's uploads, the next
layer takes the ones it misses from there (waiting if a read is still running)
and cancels the rest. Between two layers' copies the disk is otherwise idle
(about half of each token in rev 13's logs), so a wrong guess costs disk time
nobody was using. Same output with and without (bit-identical logits on a test
model, every staged expert checked against the file). `FLASHNEXT_PREFETCH_THREADS`
(2) and `FLASHNEXT_PREFETCH_MIB` (32) tune it.

Rev 14 measured it (balanced, three requests each):

| guesses per layer | decode tok/s | ms per token | expert I/O per layer |
|---|---|---|---|
| 0 | 3.81 / 4.58 / 3.82 | 245 | 2.39 ms |
| 1 | 3.78 / 4.60 / 3.74 | 247 | 2.32 ms |
| 2 | 3.99 / 4.94 / 3.98 | 233 | 2.16 ms |

Two guesses took 42% of the misses of the layers they covered (22% of all decode
misses) from the read-ahead, 58% of what was read ahead was used. One guess saves
less disk time than the guess itself costs to compute. So since rev 15 the
**balanced preset reads 2 guesses ahead by default** (log: `read-ahead 2 predicted
experts/layer`). `FLASHNEXT_PREFETCH_K=N` overrides any preset.

Rev 15 measured it again, ms per decode token without → with 2 guesses: balanced
237 → 237 (3.82 / 4.85 / 4.02 vs 3.99 / 4.68 / 3.94 tok/s), quality 293 → 285
(3.33 / 3.47 / 3.34 vs 3.39 / 3.69 / 3.36), fast 175 → 185. 3 guesses on balanced:
3.14–4.98, no better. The read-ahead does save disk time (balanced 114 → 103 ms per
token), but computing the guesses adds ~10 ms per token of graph work, so it is a
small gain at best. Rev 16: balanced 238 → 234, quality 295 → 315. So since rev 17
only balanced reads 2 ahead; fast and quality read none.

The log now splits each decode token (also every 2048 decode layer calls):

    flashnext decode per token: X ms = expert I/O + waiting for the GPU + between layers + between tokens

where *between layers* is the graph work (CPU and GPU) from one expert layer's
copy to the next, and *between tokens* is the output layer, sampling and the next
graph. Rev 14 measured, per token: balanced 245 ms = 113 expert I/O + 5 waiting
in the copy + **115 between layers** + 11 between tokens; fast 182 = 69 + 5 + 97 +
11; quality 299 = 158 + 6 + 124 + 11. So about half of every token is the graph
work between two expert layers (~2.0–2.6 ms per layer, growing with the experts
per token), not the disk. Rev 15 splits that further: with `GGML_SCHED_TIMING=N`
the scheduler logs every N graphs how long each graph spends copying activations,
waiting for the GPU before the expert copy (the previous layer's GPU work),
in the expert copy, recording and submitting the GPU work, and running CPU ops
(`fn-bench.sh flashnext` sets it). Its last row also runs the Vulkan perf logger
over a whole server run for the GPU time per op. (In rev 15 both came out empty:
the timing interval was 4096 graphs, more than a bench server runs, and the perf
logger tripped an assertion on the uploads the expert cache leaves in flight.
Rev 16 logs every 128 graphs and lets the perf logger finish those uploads first.)

Rev 16 measured both. Of the ~115 ms between expert layers per token, ~28 ms is
recording and submitting the GPU work and ~5 ms copying activations; **~80 ms is
waiting for the GPU**. And the GPU ops of a Flash-Next token ran 3–4× slower than
the same kinds of op in Inkling: the LM head (q5_K, 437 MB) took 4.85 ms, about 90
GB/s, where Inkling's (318 MB) takes 0.92 ms, ~350 GB/s; small ops (add, mul,
rms_norm) 8–26 µs instead of 2.5–7. The likely cause is the GPU clock:
cyan-skillfish-governor lowers the clock when the GPU is less than ~80% busy
(its default load target), and during Flash-Next decoding the GPU waits for the
disk about half of the time. Inkling keeps the GPU busy, so it runs at full clock.

Rev 17 checks this: every bench row logs the GPU clock and load from sysfs while
the requests run, and `fn-bench.sh clock` (~6 min) runs balanced under the
governor and then with the clock fixed through the governor's D-Bus interface
(`FN_GPU_FIXED_MHZ`, default 2000; needs `dbus.enabled = true` in the governor's
config.toml; the clock goes back to the governor afterwards, also if the script is
interrupted). `FN_GPU_FIXED_MHZ=2000 ./fn-all.sh` adds that row to the full run.

**Measured with the GPU pinned at 2000 MHz** (rev 18 build, 2026-12-09), against
the same build under the governor:

| | under the governor | pinned 2000 MHz |
|---|---|---|
| Flash-Next balanced, tok/s (warm / 1 / 2) | 3.98 / 5.00 / 4.12 | 5.16 / 6.41 / 5.16 |
| ms per token (expert I/O + between layers + rest) | 229 (105 + 108 + 16) | 179 (114 + 55 + 11) |
| Flash-Next fast | 5.96 / 5.92 / 5.48 | 7.69 / 8.43 / 8.03 |
| Flash-Next quality | 3.34 / 3.58 / 3.31 | 4.31 / 4.57 / 4.07 |
| Flash-Next prompt (balanced, tok/s) | 17–25 | 18–26 |
| Inkling tg128 (rev 17 graph) | 61.2 | 61.2 |
| 27B tg128 | 23.17 | 22.94 |

So the governor costs Flash-Next a quarter of its speed and costs the others
nothing (they keep the GPU busy, so it already runs them at full clock). At 2000 MHz
the GPU is busy only ~13% of a Flash-Next token, and the disk reads are two thirds
of it. With the clock pinned, reading 2 guessed experts ahead made no difference
(179.4 vs 179.9 ms).

What to do about it is a governor setting, not an engine change: either pin the
clock while serving Flash-Next, or lower the governor's load target so that a GPU
that is ~13–30% busy counts as busy enough to stay up (in its config.toml, under
the load target; check the key names in your version). The governor's D-Bus fixed
clock did not take in the rev 18 run; since rev 19.1, `fn-bench.sh clock` prints
busctl's error and whether the service is on the system bus.

Rev 17 confirmed the low clock: during Flash-Next balanced decoding the GPU ran at
**585 MHz on average (91% of samples below 1500 MHz), 34% busy**; fast 741 MHz,
quality 566 MHz. `./fn-all.sh clock` (~15 min) now runs the A/B for all three
models: Inkling and the 27B with llama-bench, Flash-Next balanced with the server,
each under the governor and then at `FN_GPU_FIXED_MHZ` (2000), with the clock
logged.
The scheduler timing now averages only graphs under a second (decode tokens), so
the prompt batches no longer skew it, and `GGML_VK_PERF_LOGGER_SHAPES=1` adds
output shapes to the perf logger's op names (the gpu-ops row sets it).

### Rev 20: expert cache

With the clock pinned, expert reads are ~114 of the 179 ms of a balanced token
(~78% of the selected experts are already in the cache). Rev 20 adds two things for
that part:

**Cache-aware routing** (opt-in, `FLASHNEXT_CACHE_AWARE_RANK=N`, default 0 = off).
While decoding (ubatch of 8 tokens or fewer), an expert that a token ranks N+1 or
later and that is not in the GPU cache is not read from disk: it adds nothing to that
token's output, the same as an expert dropped by Dynamic K. Experts ranked 1..N
are always loaded, and experts already in the cache are always used, whatever their
rank. Prompt batches are not affected. Balanced keeps 3 to 6 experts per token, so
`=3` only touches the 4th to 6th (the lowest router weights); quality's minimum is 4.
The server log prints how many selected experts were not loaded, per layer call.
It changes the output, so it stays off until its KL divergence and speed are
measured: `fn-bench.sh flashnext` has the rows `balanced-aware3` and
`quality-aware4`, and a KL divergence run (llama-perplexity, 2 × 256 tokens decoded
one at a time, balanced vs balanced with rank 3 and 4).

**Routing traces and a cache simulator.** The `balanced-default` and `quality`
rows record the expert routing of every layer call (`LLAMA_MOE_CACHE_TRACE`, about
4 bytes per expert per layer per token, a few MB per row), and `fn-cache-sim.py`
replays it through copies of the cache to show what other policies would have read:

    python3 fn-cache-sim.py results/<run>.balanced-default.trace --log results/<run>.balanced-default.log

| row | what it is |
|---|---|
| engine: ClassLRU | the engine's policy (recency × frequency classes, CRF half-life 128 tokens) |
| cache ×0.9 … ×1.5 | the same policy with a smaller or larger cache |
| half-life 32 … 8192 | the same policy, weighing old uses more or less |
| plain LRU | least recently used only |
| cache-aware, keeps the first N | cache-aware routing, and how many experts per token it does not load |
| Belady | optimal replacement (needs the future): no policy can miss less at this size |

The gap between the engine and Belady is what any better replacement policy could
still gain; the ×1.25 and ×1.5 rows are what memory would buy instead. Only a
measured gain on the board changes the defaults (simulator: `moe-cache-tune.py`
from llama.cpp's scripts, next to it in this folder).

**Rev 20 board results** (GPU pinned at 2000 MHz):

| row | tok/s (warm / 1 / 2) | ms per token | decode hit rate |
|---|---|---|---|
| balanced | 5.11 / 6.41 / 5.25 | 179 | 77.5% |
| balanced, cache-aware keeps 3 | 6.91 / 8.77 / 4.23 | 128 (before a disk slowdown in request 3) | 86.0% |
| fast | 7.65 / 8.50 / 8.22 | 122 | 79.1% |
| quality | 4.34 / 4.67 / 4.15 | 226 | 80.6% |
| quality, cache-aware keeps 4 | 6.00 / 5.70 / 8.32 | 153 | 86.3% |

KL divergence against balanced (2 × 256 tokens): keeps 3 0.55 (same top token 67%),
keeps 4 0.47 (68%): far too much for a default. The simulator matched the server's
hit rates (77.5% vs 77.54%, 80.5% vs 80.55%) and showed that the replacement policy
is as good as it gets without knowing the future (other half-lives ≤ 1%, LRU +9–13%,
moving cache between expert groups ±0.3%; Belady −36 to −39%), while a 25% bigger
cache would miss 18–25% less.

### Rev 21: cache-aware routing keeps the router weight

Flash-Next normalizes its router weights. A Dynamic K drop therefore gives the
dropped expert's weight to the kept ones (they are renormalized to sum 1), but rev 20's
cache-aware routing left the skipped expert's weight in place and only zeroed its
output, so each skip shrank that token's expert output by the skipped share. Rev 21
renormalizes over the experts the cache actually loaded (the mask comes from the
cache's slot lookup on the GPU, after the copy callback, so it sees the plan of the
same token): a skip is now exactly a Dynamic K drop. `FLASHNEXT_CACHE_AWARE_RENORM=0`
gives rev 20's behaviour. Checked on the test model: with nothing skipped the output
is identical (KL divergence 0); with a nearly empty cache, keeping 1 expert came out
much closer to Dynamic K 1:1 (KL divergence 0.35, rev 20 weighting 0.80). Cache-aware
routing stays off by default until the board says otherwise.

**`./fn-cache-test.sh`** (~60 min) finds Flash-Next like `fn-all.sh`, runs
`fn-bench.sh cache` and packs everything into `fn-cache-test-<date>.tar.gz`:

- server rows: balanced, balanced keeping 3, fast, quality, quality keeping 4, and
  balanced with the expert cache 512 and 1024 MiB bigger (`FN_CACHE_EXTRA_MIB`);
  every row now also logs the lowest MemAvailable during its requests;
- KL divergence against the full model (all 10 experts per token, `--moe-dynamic-k off`)
  for fast, balanced, quality, balanced keeping 3 (rev 21 and rev 20 weighting) and
  quality keeping 4 and 5, plus the full model against itself (noise floor); 2 × 512
  tokens of this README decoded one token at a time (`FN_KLD_CTX`, `FN_KLD_CHUNKS`).
  The cache-aware runs use the cache size of their server row;
- the recorded routing replayed through `fn-cache-sim.py`.

`fn-bench.sh flashnext` (in `fn-all.sh`) keeps only the presets and the simulator.

**Rev 21.1 (scripts only):** rev 21's first board run hung at `balanced-cache+1024`. The
server gave an empty answer (killed or crashed). The curl/python pipeline failed under
`set -e`, so `fn-bench.sh` exited on the spot. Its GPU sampler was left running in the
background, still holding the output pipe open, and `fn-cache-test.sh` waited on it
forever. Now:

- every request has a time limit (`FN_REQ_TIMEOUT_S`, 600 s), a failed request ends
  its row, and the row goes on to the next;
- a server that does not stop is killed (SIGKILL after 20 s); one that survives even
  that (stuck in the GPU driver) ends the run with a note to check
  `journalctl -k` and reboot;
- the sampler no longer holds the output and ends with its script;
- the bigger-cache rows run only while the previous row's lowest MemAvailable leaves
  room for the next step: the extra MiB, plus the watchdog's 700 MiB, plus a margin
  (`FN_CACHE_MARGIN_MIB`, 400);
- Ctrl+C still packs the archive, and kernel messages about memory or amdgpu during
  the run are added to the log;
- `FN_CACHE_PARTS="kld sim" ./fn-cache-test.sh` skips the server rows. It reuses the
  cache sizes and routing traces of the newest earlier run in the folder, and packs
  that run's files too.

**Rev 21 board results** (`fn-cache-test.sh`, GPU at 2000 MHz). KL divergence to the
full model (all 10 experts), 2 × 512 tokens decoded one at a time; the full model
against itself gave 0.000:

| config | KL divergence | same top token | ms per token |
|---|---|---|---|
| fast | 0.80 | 62% | 121 |
| balanced | 0.41 | 73% | 179 |
| quality | 0.15 | 83% | 223 |
| balanced, keeps 3, skipped weight to the others (rev 21) | 0.49 | 73% | 137 |
| balanced, keeps 3, skipped weight left out (rev 20) | 0.42 | 72% | 137 |
| quality, keeps 4 (rev 21 weighting) | 0.30 | 78% | 182 |
| quality, keeps 5 (rev 21 weighting) | 0.22 | 80% | – |

Rev 21's renormalization was a step back. A bigger cache does not fit: during
balanced the lowest MemAvailable was 1,308 MiB, so +512 MiB would leave less than the
watchdog's 700 (the rev 21 +1024 row was most likely killed by it).

### Rev 22: balanced uses cache-aware routing

- **Balanced keeps 3 experts per token and uses its 4th to 6th only if they are in
  the GPU cache** (`--moe-cache-aware 3` in the preset; `--moe-cache-aware 0` or
  `FLASHNEXT_CACHE_AWARE_RANK=0` turns it off). Measured twice at about 128–137 vs
  179 ms per token (+31% tok/s) for a KL divergence of 0.42 vs 0.41. Fast and quality
  keep it off. `--moe-cache-aware N` works with any preset.
- **A skipped expert's output is left out** again (rev 20's weighting);
  `FLASHNEXT_CACHE_AWARE_RENORM=1` gives rev 21's.
- **`FLASHNEXT_DYN_K_RENORM=0` (test option):** Dynamic K normally scales the kept
  experts' weights up so they sum to 1, which is what made rev 21 worse. With this
  option they keep the weights they have in the full model (normalized over its own
  top 10), and a dropped expert just leaves its share out. Keeping all experts gives
  the same output either way (checked: KL divergence 0.000006). On the random test
  model it lowered the KL divergence of fixed K=4 from 0.17 to 0.15 and of balanced
  from 0.23 to 0.06; the board decides.
- `fn-cache-test.sh` (~55 min) measures: speed of balanced (new default), balanced
  without cache-aware routing, fast, quality, quality keeping 4 and 5; the KL
  divergence of each preset and variant, each also with `FLASHNEXT_DYN_K_RENORM=0`
  ("-keepw"); and the simulator. Every row saves its generated text and prints how
  much of it repeats (the decode speed depends on the text). The bigger-cache rows
  are off (`FN_CACHE_EXTRA_MIB="512"` to try).

**Rev 22 board results** (KL divergence to the full model; "full-model weights" =
`FLASHNEXT_DYN_K_RENORM=0`, same speed since the same experts are read):

| config | scaled up to sum 1 | full-model weights | ms per token |
|---|---|---|---|
| fast | 0.85 | 0.47 | 121 |
| balanced without cache-aware routing | 0.39 | 0.27 | 178 |
| balanced (keeps 3) | 0.46 | 0.30 | 134 |
| quality | 0.13 | 0.10 | 227 |
| quality, keeps 4 | 0.21 | 0.17 | 166 |
| quality, keeps 5 | 0.17 | – | 165 |

The quality rows' replies looped (the bench prompt was a list of sentences sent
without the chat template), so their speeds are optimistic.

### Rev 23: Dynamic K keeps the full-model weights

- **Dynamic K no longer scales the kept experts up.** The model normalizes its router
  weights over its own top 10; Dynamic K used to renormalize over the experts it kept,
  which inflated each of them by up to 1/0.6. Now every kept expert has the weight it
  has in the full model and a dropped expert just leaves its share out. Measured gain
  above, for every preset, at no speed cost. `FLASHNEXT_DYN_K_RENORM=1` restores the old
  weighting. The server log shows which one is used ("kept experts at their full-model
  weights").
- **Fixed evaluation text:** `fn-kld-text.txt` (rev 22's README) for the KL divergence
  in `fn-cache-test.sh` and `fn-profile.sh`, so numbers compare across revs (the README
  changes every rev: balanced measured 0.41 on rev 21's text and 0.39 on rev 22's).
- **Bench requests go through the chat endpoint** (`/v1/chat/completions`, the model's
  chat template), so the model answers instead of continuing the list; the saved
  replies include the thinking part.
- `fn-cache-test.sh` (~45 min): speed of balanced, balanced without cache-aware routing,
  fast, quality, quality keeping 4 and 5; KL divergence of the same, plus balanced with
  the old weighting (on the frozen text it should repeat rev 22's 0.46, and balanced
  rev 22's 0.30).

**Rev 23 board results** (fixed text, chat requests; ms per token / KL divergence to the
full model): fast 110 / 0.47, balanced 134 / 0.31, balanced without cache-aware
routing 179 / 0.26, balanced with the old weighting – / 0.46, quality 279 / 0.10,
quality keeping 4 158 / 0.18, quality keeping 5 186 / 0.16. Fast, balanced without
cache-aware routing and quality repeated rev 22's values to six digits.

### Rev 24: elastic expert cache (opt-in)

The cache size used to be fixed at load. With `--moe-elastic-cache` it follows the free
memory instead:

- Each bank of the cache (one per expert tensor and group of layers) is a Vulkan
  sparse-residency buffer: it keeps its full size in the GPU's address space, but has
  memory only where it is committed, in blocks of 8 MiB (`GGML_VK_SPARSE_BLOCK_MIB`).
  The graph is unchanged (still one bank tensor per expert matmul).
- A thread reads MemAvailable every 200 ms. Below 768 MiB
  (`FLASHNEXT_ELASTIC_LOW_MIB`) it gives back what is missing plus 128 MiB at once.
  Every group keeps the same share of its slots, and never fewer than it needs for a
  decode step (8 tokens' worth, or a quarter of its slots). Above 768 + 256
  (`FLASHNEXT_ELASTIC_GROW_GAP_MIB`) + 128 MiB for 1 s it takes back all the room above
  768 + 256 MiB at once, up to the planned size plus `--moe-cache-extra` (rev 25; rev 24
  used a 512 MiB gap and 128 MiB per 3 s).
- Slots that are given back lose their experts (they are read from disk again when
  needed); the output does not change. Resizing waits until the GPU is idle: between
  requests the thread does it at once, during a request before the next token.
- The server log shows every resize ("flashnext elastic cache: MemAvailable 640 MiB <
  768 MiB, 6155 -> 5480 MiB") and a summary at exit.
- With it on, a ubatch uses the cache only if its experts fit the smallest size the cache
  can shrink to. Decoding is unaffected; short prompts (9–32 tokens) can read their
  experts directly.

Board results (2026-12-10, GPU pinned at 2000 MHz; ms per decode token, decode hit rate):

| row | tok/s (warm / 1 / 2) | ms/token | hit | cache |
|---|---|---|---|---|
| balanced | 6.55 / 8.47 / 7.42 | 133.9 | 84.9% | 6031 MiB, plain |
| balanced, elastic | 6.46 / 8.45 / 7.16 | 136.4 | 84.9% | 6123 MiB, no resizes |
| balanced, elastic, extra 512 | 6.50 / 8.51 / 7.52 | 133.5 | 85.1% | 6154 → 6274 MiB |
| balanced, elastic, memory hog | 4.86 / 5.50 / 5.81 | 184.7 | 72.3% | 6213 → 2093 → 3405 MiB |

- The sparse buffers cost nothing measurable, and the output is the same as the plain
  cache's (KL divergence to six digits). A plain cache 1 GiB smaller gives the same output
  too: the cache-size effect of the random test model does not exist on the real model.
- Bug, fixed in rev 25: the memory hog arrived during a 24 s prompt; while the GPU was busy
  the monitor subtracted the deficit again on every 200 ms check, so the cache gave back
  4.1 GiB for a 330 MiB deficit, and took it back in 128 MiB steps.
- The extra 512 MiB hardly grew: MemAvailable stays at 1.2–1.3 GiB, below the old
  threshold of 1408 MiB (rev 25: 1152 MiB).
- The cache cannot shrink in the middle of a ubatch: during a long prompt a hog is answered
  only when the ubatch ends (tens of seconds). Keep `FLASHNEXT_ELASTIC_LOW_MIB` well above
  the watchdog's 700 MiB.

### Rev 25: overlap, speculative decoding in NVMe mode, elastic fixes

- **`--moe-overlap`** (opt-in). Per MoE layer the engine read that layer's experts from
  disk (~1.6 ms per layer call at 2 GHz), then recorded and submitted the next GPU split
  (~0.5 ms), one after the other. Now the expert uploads and the slot map are recorded
  first (from pinned staging memory, followed by a barrier), the reads keep running on the
  I/O threads while the scheduler records the split, and a one-shot hook in the Vulkan
  backend waits for the reads right before the work is submitted. The slot map used to go
  from plain host memory, which made the Vulkan backend submit and wait at once; with
  `--moe-overlap` it goes through the pinned staging buffer as well. The log line
  "flashnext overlap: N layer calls read while the split was recorded, x ms/call recorded
  meanwhile, y ms/call still waited" shows what was hidden. Lavapipe: replies and KL
  divergence identical, 0.5 ms/call recorded during the reads.
- **`--nvme-spec`** (opt-in) keeps speculative decoding in NVMe mode. With
  `--spec-type draft-mtp` the MTP block is loaded: its dense part goes to the GPU (counted
  in the cache budget), its experts are read through the target's expert cache (the MTP
  context shares it), and the next-layer prediction no longer reaches into the MTP block.
  If the GGUF has no MTP block, draft-mtp is dropped with a warning (the ISTA-DASLab
  Flash-Next IQ3_XXS: "0.0 GiB MTP"). `--spec-type ngram-mod` drafts from the text itself
  and needs no extra weights. Checked on lavapipe with a test model that has an MTP block:
  NVMe mode with MTP drafting gives the same replies as regular mode with MTP drafting,
  with a small and a large cache and with `--moe-overlap`. (On the random test model
  speculative decoding itself changes some greedy replies in regular mode too: the
  verification batch rounds differently.)
- **Elastic cache fixes**: the shrink target comes from what is committed (the deepest
  shrink asked for, not the sum); regrowth takes all the room after 1 s; grow gap 256 MiB.

`./fn-rev25-test.sh` (~50 min) measures balanced and quality-aware4 with and without
`--moe-overlap`, balanced with n-gram drafts (and with MTP 1 and 2 if the GGUF has an MTP
head), the elastic rows (extra 512, memory hog), and the KL divergence of overlap vs plain.
`FN_MODEL2=/path/to/model.gguf ./fn-rev25-test.sh` adds rows for a second MoE (e.g.
Qwen4-35B-A3B, the same qwen4exp architecture): balanced, all experts with and without
overlap, and MTP 1 and 2.

Rev 25 board results (2026-12-10, pinned 2000 MHz): overlap gives the same output (KL
divergence identical to six digits), decode +4–10% tok/s on balanced and +8–13% on
quality-aware4, KL runs 6–8% shorter. n-gram drafts: 13 of 128 drafted tokens accepted,
−25% tok/s on chat text, so leave them off. The ISTA-DASLab Flash-Next GGUF has no MTP
head. `--moe-cache-extra 512` grew right after load, before the first prompt's compute
buffers were in use, and the requests then left only 770 MiB free.

### Rev 26: speed under the GPU governor

- **Overlap is on by default** (`--no-moe-overlap` or `FLASHNEXT_OVERLAP=0` for the old path).
- **`--gpu-boost MHZ`** (opt-in). Flash-Next keeps the GPU busy only ~13% of a decode
  token, in short bursts between expert reads, so cyan-skillfish-governor (load target
  0.80–0.95) holds the clock near 600 MHz and decode is ~25% slower than at 2000 MHz
  (rev 17–19). With the flag, the engine asks the governor for its performance mode
  (D-Bus `SetFixedFrequency`, the same call as the governor's own
  `cyan-skillfish-performance-mode` wrapper) when a ubatch starts, and sets `Enabled`
  back to false 3 s after the last ubatch started or finished. Between requests the
  governor is in charge again. If performance mode is already on when the server starts
  (you pinned it), it is left alone. A marker file (`$XDG_RUNTIME_DIR/flashnext-gpu-boost-UID`)
  records the process holding the boost, so the next start gives the clock back if a
  server was killed while boosting. The log shows "flashnext GPU boost: N times on, x s in
  total" at exit. Under Unsloth Studio set `LLAMA_ARG_GPU_BOOST=2000`.
- **Elastic growth** waits until ubatches have run for a second (5 samples while computing)
  and grows only into the room above 768 + 256 MiB at the lowest MemAvailable seen while
  computing, then waits for another second of computing before the next grow.

`./fn-rev26-test.sh` (~45 min) runs with the governor in charge (do not pin): balanced as
configured, with `--gpu-boost 2000`, with the boost but without overlap, with the
governor's load target lowered to 0.05–0.20 for one row (`SetLoadTarget`, put back
afterwards and on exit), quality-aware4 with and without the boost, and the elastic rows
with the boost. Every row logs the GPU clock during its requests.

Rev 26 board results (2026-12-11, governor in charge, user config load target
0.50–0.65): see the table in the `--gpu-boost` row. Lowering the governor's load target to
0.05–0.20 decoded as fast as the boost, but two prompts were ~65% slower and it would
also raise the clock for light desktop work. `--moe-cache-extra 512` grew during the first
prompt and free memory fell to 753 MiB before the cache gave it back.

### Rev 27: new llama.cpp base, new defaults

- Rebased on llama.cpp b13190. Upstream reworked its expert cache since b13019 (lookup and
  fill inside the graph for CUDA, pipelined direct-I/O uploads, a host weight copy per
  split); these patches keep their own cache, which covers the same ground on Vulkan
  (O_DIRECT staging, overlap, read-ahead), and adopt the scheduler's per-split host weight
  copies. Lavapipe: KL divergence identical to the rev 26 build (b13019), MTP drafting
  through the shared cache works as before.
- Defaults: `--gpu-boost 2000` in NVMe mode, overlap on, elastic cache on without extra
  growth. `--gpu-boost 0`, `--no-moe-overlap`, `--no-moe-elastic-cache` give rev 26's
  behaviour.
- The patches are split into three (`ggml`, `llama`, `common/tools`) and `build.sh` builds
  them on a fresh llama.cpp checkout.

### Rev 28: a second drive (experimental)

The BC-250's M.2 slot is PCIe 2.0 x2 (~1 GB/s), and the expert reads already reach
730–800 MiB/s while gathering, so balanced spends ~74 of its 134 ms per token on the disk.
`--moe-mirror DIR` adds a second path:
- Each mapped model file gets a second O_DIRECT descriptor for `DIR/<same name>`, opened when
  it is first read. The copy is checked first: same size, same first MiB, and the same 64 KiB
  at 15 places through the file.
- The I/O pool gets `--moe-mirror-threads` extra threads (default 2) that read from the
  copies. All threads take 256 KiB chunks from one queue, so the faster drive reads more.
  The mirror threads leave the last 2 chunks of a batch to the main drive's threads, so a
  slower USB drive does not hold up the end of a layer. If a read from the copy fails, the
  chunk is read from the main drive.
- The read-ahead keeps using the main drive.
- Exit log: "flashnext mirror: X MiB of them read from the copy on the other drive (Y%)".

RAID0 across the two drives would not help: every stripe waits for the slower drive. Putting
half of the shards on each drive would not help either, because the layers read one after
the other.

`fn-disk-test.py --a MODEL-FILES --b COPIES` measures random 256 KiB O_DIRECT reads from
each drive alone (1, 2, 4 and 8 in flight) and from both at once, and gives a verdict.
`FN_MIRROR=DIR ./fn-rev28-test.sh` runs it, compares the copy byte for byte with `cmp`, and
measures balanced (also with 4 mirror threads), quality-aware4, quality and a long prompt,
each with and without the copy, plus the KL divergence. Lavapipe: identical KL divergence
with and without a copy, about half of the bytes read from the copy, and a copy with 4
changed bytes is refused.

### Rev 29: substitution cache-aware routing (experimental)

From the [AIEngineOnSmallUniMem](https://github.com/LaRazaDelSol/AIEngineOnSmallUniMem) review
(a Flash-Next engine for the PS5, where it took decode from 45.5 to 57.6 tok/s at a KL divergence
of 0.02 to exact routing). Our cache-aware routing (rev 21–22) *drops* an uncached expert after
rank N; substitution keeps the expert count and swaps in a cached one instead.

- The graph of a single-token ubatch also emits the router's top 16 candidates and their
  weights (graph outputs).
- The copy callback scores each candidate log(w) + B if it is in the GPU cache or in the
  read-ahead, log(w) otherwise. Only an uncached kept expert can lose its place, and only a
  ready candidate outside the kept set can take it. The weakest loser meets the strongest
  winner while the winner scores higher, which gives the best k by score. Dynamic K keeps
  its own count: candidates the mass threshold dropped can come back as substitutes.
- The device slot map points the displaced expert at the substitute's slot. The slot map now
  has a second half with a weight factor per expert in 1/2^24 (w_sub/w_displaced, 1 elsewhere),
  looked up in the same get_rows as the slots, because every read of a host weight starts a
  split with its own copy callback. The factor multiplies the router weight, so the substitute
  gets its own full-model weight (`FLASHNEXT_ROUTE_RENORM=1`: then back to the old sum, as
  AIEngine does).
- With B = 0 nothing is added to the graph. The bigger slot map changes no output: lavapipe KL
  0.287969, identical to rev 28.
- Exit log: "flashnext route: X of Y kept experts (Z%) replaced by a cached candidate, ...,
  displaced router weight W% of the kept on average". AIEngine found quality tracks the
  displaced weight: up to ~6% was not measurable, 9% cost +1% perplexity, 15% cost +3.7%.
- `--moe-route-bias-mtp B` routes the MTP draft context only, so the output stays exact.
- Costs: the candidates keep Vulkan's fused top-k MoE kernel from matching those layers (a few
  more dispatches per layer), plus a 128-byte read per layer.

Lavapipe, random-weight test model (8 experts per token, balanced with the rank-3 drop off,
160 MiB cache, 2 × 128 tokens, one sequence; random weights, so only the direction counts):

| run | KL to the full model | kept experts replaced | displaced weight | misses / layer call |
|---|---|---|---|---|
| off | 0.2880 | – | – | 2.35 |
| B = 1 | 0.3094 | 4.9% | 0.47% | 2.25 |
| B = 1, renormalized | 0.2999 | 4.6% | 0.48% | – |
| B = 3 | 0.3890 | 13.4% | 2.34% | 2.06 |

MTP draft routing (B = 1 and 5) gave the same greedy text as without it. `fn-rev29-test.sh`
(~75 min) measures it on the board: balanced with B = 1 and 2, with the rank-3 drop off,
quality with B = 1, q8_0 KV (more room for the expert cache), a long prompt with
`--nvme-ubatch 4096`, MTP draft routing if the GGUF has an MTP head, and the KL divergence of
each. Its KL runs decode one sequence at a time (`-b` = context), because substitution
routes single-token ubatches only, so their numbers do not compare with earlier revisions'.

### Rev 30: the fitted read-ahead predictor (removed in rev 42)

Rev 30 could guess the next layer's experts with a matrix fitted to the model (a ridge correction of that layer's router, after
AIEngineOnSmallUniMem) instead of with the router itself. It guessed much better and ran no faster: balanced took 93.4 ms a token
with it against 89.3 in the first board run, 93.0 against 93.2 in the second. The disk is busy all the time, so better guesses only
change the order of the reads. Rev 42 removed it, with `--moe-predictor`, `FLASHNEXT_PRED_DUMP` and its two scripts.

### Rev 42: b13666, six patches

**The series.** The eighteen patches of rev 41.5 followed the revisions, so later ones kept rewriting earlier ones: 13,924 changed lines
for a result of 11,897. They are now six, by subject. The cleanup was checked on the old base first: 14 runs on small random models
(NemoChonk, Flash-Next, Qwen 3.5 MoE, Inkling-2; regular and NVMe mode, single tokens and prompts) gave the same perplexities and
cache hit rates as rev 41.5, digit for digit.

**What went.** The fitted predictor (above), the two Inkling fusions that measured slower or neutral in rev 18, and the switch for the
mix layout that upstream now has. About 250 comments lost their "rev NN:" prefix; those that cite a measurement kept it.

**The new base.** Flash-Next, Qwen 3.5 MoE and Inkling-2's decoding give identical results on b13666; Inkling-2's prompts differ in the
sixth digit (upstream's OUT_PROD mix). NemoChonk differs, also in regular mode, and `llama-fn-dump` shows where: a small matrix product in the
gated delta net (result 3 × 256 there) went through the general matmul shader, which rounds f32 inputs through f16 (3e-4 off the CPU's result), and since
#35102 a shader for very small K computes it in f32, equal to the CPU to the last bit. KLD on the small model against rev 41.5's
exact run: quality 0.0920 (before 0.0933), balanced 0.1020 (0.1021).

**Upstream changes that matter here:** #35102 (above, once per delta-net layer and token), #27332 (batches of up to 64 tokens use the
mat-vec path for the expert matrices, so short prompts), #34419 (faster get_rows for short rows). On the board the
time between the layers went from about 18.9 to 17.9 ms a token; they were not measured one by one. Upstream's own settings file moves from `~/.config/llama.cpp` to `~/.config/llama` (#35229); this project's files stay in
`~/.cache/llama.cpp-bc250`.

### Rev 41.5: what drafting costs, and its memory

**Why drafting loses.** The estimate in the next section was that a batch of 2–3 tokens pays the time that is not disk (about 27 ms)
once. On the board that time was 26.2 ms per token kept with one draft against 26.7 without: the longer checking batch and the
draft pass use up what the accepted drafts save. The disk time went from 12.1 to 24.7 ms, because two tokens need more
different experts than one, and the experts of rejected drafts are read too. At 2 drafts and quality it was 74.2 against 26.3.

**The memory.** A draft context adds three things the launcher did not count: the hidden states of a logical batch on the GPU
(`n_batch` × `n_embd` × 4 bytes, 192 MiB at 16384 tokens, a size layer-major prompts brought), its own F16 K/V and indexer cache
(80 MiB at 64k) and larger compute buffers (82 MiB, 128 are kept). They are now part of the reserve.

**The cache's limit.** Normally the compute buffers of a prompt are freed at the first decode batch, and the elastic cache grows into
them. With a draft context two contexts share those buffers, so they stay (2.0 GiB). Memory that is allocated but not yet written
still counts as MemAvailable, so the monitor let the cache grow by ~600 MiB while the server started, and the first prompt then
wrote to the buffers. `set_drafting()` pins the limit to the start size when an MTP context attaches to the cache. In the
sandbox, with a 96 MiB cache, the old build grew to 215 MiB with drafts, the new one stays at 95, and without drafts it still grows.

**A correction to rev 41.4.** The cache does grow during a warm start while idle: on the board from 6.1 to 9.2 GiB, and the first
prompt took ~1.5 GiB of it back (in 22 ms). About 1.5 s of the 8 s of reading is lost that way.

### Rev 41.4: warm start while idle, routing for batches that check drafts

**Warm start while idle.** `--moe-warm on` reads the hot list before the server listens. With `idle`, the server's task loop calls
`llama_flashnext_warm_step()` whenever its queue is empty. A step takes the next 32 experts of the list (sorted by CRF) that are
not cached, plans them into free slots and reads them in one batch; then the queue is checked again. It runs on the thread
that decodes, so it cannot overlap with a request. Nothing is evicted for it: when no slot is free it stops, and tries again in
the next pause (the cache grows while decoding). The memory monitor does not count these steps as computing, so they don't make
the cache grow by themselves.

**Drafts.** Checking N drafts is one batch of N + 1 tokens. Until now the routing candidates and the predicted experts were only
computed for one token, so a checking batch loaded every expert that was not cached. `--moe-spec-tokens` (1–8) sets the largest
batch that gets both.
- A slot map maps an expert to its slot, which is enough for one token. Two tokens may want different substitutes for the same
  expert, or one may keep it, so the slot map has one section of 2 × n_expert entries per token, and the lookup adds
  t × 2 × n_expert to the ids of token t.
- Each token is routed on its own. Then a substitution is taken back if another token of the batch loads the displaced expert
  anyway.
- The predicted experts of all tokens go to the read-ahead, which skips duplicates.
- With drafts, the log's "decode per token" times are per step: the checking batch plus the MTP block's calls.

With one token per batch nothing changes: the KLD run of the previous build is reproduced digit for digit.

What drafting can gain is an estimate until the board has run it. With Omko's IQ3_XXS about 27 of balanced's 34 ms a token are
not disk time, and a batch of 3 tokens should pay most of that once. Against it stand the reads for three tokens, the draft
passes and the drafts that are thrown away.

**The KLD runs' cache.** `set_prompt_room` also lifts the cache's limit to its capacity. It was only called when the prompt's
compute buffers were larger than decoding's, which is never true at ubatch 1.

### Rev 41.3: the quality preset and the quant

The quality preset's KLD has three parts: the quant, dynamic K (4–8 experts at 80% of the router's weight) and the
substitution of cached experts. With the 4-bit experts the quant adds nothing, dynamic K 0.035 (quality-exact, rev 39) and
the substitution about 0.04. IQ3_XXS brings 0.032 of its own. The substitution's part grows roughly with the square of the
displaced router weight, so halving the bias (12.4% → 6.7% displaced) takes off about as much as the quant adds:
0.097 → 0.067, for 23 ms more expert I/O a token on the fixed text.

The launcher computes the bits per expert weight from the GGUF's tensor types and sizes and applies bias 0.5 under 3.5
bits, for NemoChonk's quality preset only. `--moe-route-bias` overrides it, `FLASHNEXT_ROUTE_BIAS` as well.

### Rev 41.2: the cache's limit while decoding, layer-major by default

**The limit.** Since rev 40.1 the elastic cache could grow to its size at the start plus the measured prompt room (compute
buffers for prompts minus those for decoding). The start size leaves room for more than that: the launcher also keeps
back the carried streams, the expert copies of a layer and a margin. With layer-major prompts the room is 1.5–2 GiB
instead of 3.7, and MemAvailable while decoding was 2491 MiB at 64k, 2160 at 128k and 3345 at 256k. `set_prompt_room` now sets the
limit to the capacity (start size + up to 4 GiB, at most 8 GiB on the board, the largest bank RADV can bind). Growth is
still the monitor's: one second of decoding with more than low + gap + step (1280 MiB) available, down to 1152.
`make_room` gives back what the next prompt allocates, as before.

**The start size.** When the 8 GiB bank limit cut the capacity by less than 10%, the planner scaled the start size down by
the same share (4496 instead of 5002 MiB at 64k). It now takes the planned size.

**Layer-major by default.** `layer_major` is −1 (auto): 1 for NemoChonk when the prompt room is on and the prompt batch is
above 32 tokens, so tools that decode one token at a time keep the cache path. Prompt batches are 2048 up to 32k of
context and 1024 above.

**The read-ahead is gone.** With rev 41.1's ring a 9,500-token prompt read 40.7 GiB ahead and used 24.9, and took 61.8 s
instead of 54.8. It reads every expert of a layer that is not cached, a quarter of which no token uses, and the disk is
the limit either way: only skipping reads helps, not starting them earlier.

### Rev 41.1: the memory of a layer-major prompt

`make_room(bytes)` shrinks the elastic cache until MemAvailable covers low + step + margin + bytes. That only holds for
memory that is allocated right after it. Rev 41 asked for the read-ahead ring and the carried streams together, before
either was touched, and the compute buffers' own calls then found the same memory free. On the board (64k, second prompt):
1358 MiB asked with 2208 available, 39 ms later 1574 MiB asked with 2304 available, then 666 MiB and the watchdog.

`lm_begin()` now makes room for all of it at once, then
- allocates the staging buffer at its full size (256 MiB, or the largest layer) and touches the ring;
- keeps the carried streams in `el_promised`, which `make_room` subtracts from MemAvailable; `lm_carried(n)` takes each
  stream off as it is allocated, `lm_end()` clears the rest.

**The ring** (`FLASHNEXT_LM_READAHEAD_MIB=N`, 0 by default): `lm_readahead(il)` does nothing when *il* is already being read.
Items the layer went past stay in the ring as "passed" and give up their slot only when an item of the next layer needs one:
those that were copied out nearly whole first, then the oldest. Items that were passed before a read started are not
read. An upload batch holds its items until it is copied.

### Rev 41: layer-major prompts with read-ahead, the room by default

**Why.** Prompts on the board are 85–90% disk time. A 9,500-token prompt went in as batches of 4096, 1370 and 4092
tokens, and each batch read nearly all 44.6 GiB of experts (~1 GB/s, 27–36 s). Reading them once is the only large gain
left there.

**Order.** `decode_layer_major` takes a logical batch of up to 16384 tokens (NemoChonk), cuts it into ubatches of 1024
(2048 at ≤ 32k of context) and runs all ubatches through a window of one layer before the next window starts. Between
windows the ubatches' streams (the hidden state and NemoChonk's shortcut) are carried in memory.

**Read-ahead.** `fn_layer_reader` in llama-moe-cache.cpp is a ring of O_DIRECT slots, filled in 1 MiB chunks by 4 threads
(`FLASHNEXT_LM_THREADS`) plus threads for the USB copy. When the first ubatch of layer *il* is running, `lm_readahead(il)`
queues the next MoE layer's experts. The layer's copy step takes an expert from the ring if it is there and from the disk
otherwise; ring items are grouped to at most 16 MiB per upload. The ring is min(1 GiB, a quarter of the cache), taken with
`make_room`, and 0 without the prompt room. `FLASHNEXT_LM_READAHEAD_MIB=N` sets it; under 64 MiB is off. The log line of a
layer-major prompt ends with "read-ahead N MiB: X MiB read, Y MiB used, waited Z s for it".

**Buffers.** The expert copies of a window live in the scheduler's compute buffers. When a later window needed a larger
buffer, the buffer was reallocated and its experts read again (1042 copies instead of ~616 on the test model). Every
window is now reserved with the largest ubatch first (`ggml_backend_sched_reserve`), and `ggml_gallocr_set_keep_sizes`
stops a smaller graph from shrinking the sizes again. `FLASHNEXT_LM_VERIFY=1` reads skipped experts back and compares them
with the file; `FLASHNEXT_LM_DEBUG=1` prints the copies per window.

**Compute buffers** (NemoChonk's real header, GPU + host MiB, reserved in the sandbox with the board's buffer limits;
32k with 2048 matches the board's 1600). Layer-major adds the expert copies of one layer, ~816 MiB more than token-major:

| context | ubatch 4096 | 2048 | 1024 | smaller |
|---|---|---|---|---|
| 32k | 2813 + 448 | 1601 + 224 | | |
| 64k | 2995 + 704 | 1816 + 352 | 1316 + 176 | |
| 128k | | 2360 + 608 | 1700 + 304 | |
| 256k | | | 1836 + 560 | |
| 512k | | | | 1686 + 536 (512) |
| 1M | | | | 1611 + 524 (256) |

**The indexer chunks (rev 40.3) are gone.** Each chunk used a view of the F16 mask, and the scheduler copied every view to
the GPU in addition to the whole mask: 3464 MiB of compute buffers at 128k on the board against 2744 without chunks.

**The checkpoint cut.** The server ends a prompt batch 4 + n_ubatch tokens before the end of a prompt to take a context
checkpoint there. With layer-major prompts that made a second full pass over the experts; the cut is skipped and only
the one 4 tokens before the end is left, which is enough for a second turn to resume.

**In the sandbox** (lavapipe, NemoChonk test model at 16k, 3844-token prompt): token-major, layer-major and layer-major
with read-ahead give identical replies. A Qwen MoE test model does too, also with a ring smaller than one layer. Speed
can't be judged there.

**K/V types.** NemoChonk has K/V (multi-query attention) and an indexer cache in 8 of 40 layers. Sizes and noise are in
the changelog. The 2-bit figure is for the best scale per block; `q2_0` as mainline encodes it has 0.51.

### Rev 40.3: margins and context

**Margin.** The grow callback sees the graph allocator's buffers only. On the board long prompts lost another
~200 MiB right after the buffers grew (Vulkan's internal scratch for large matrix products, context checkpoints of
54 MiB each, page cache of the USB copy), and rev 40.2 had kept exactly low + 128 MiB. `make_room` now keeps
`low + step + bytes + el_margin` free. The monitor records `el_prompt_low`, the lowest MemAvailable while a prompt runs;
at the release after the prompt, a shortfall under low + step is added to the margin (cap 1 GiB).

**Indexer chunks** (removed in rev 41: they used more memory on the board). `build_indexer_mask` splits the batch's query tokens into chunks of 512: for each, views of q
(`[dim, heads, chunk, streams]`), the weights and the F16 mask rows go into `ggml_lightning_indexer`, then `ggml_top_k`;
the chunk's top-k is expanded into the graph before the next chunk's scores, so the allocator can reuse the score
buffer, and the indices are concatenated along the token dimension (I32, `top_k × tokens`). The mask built from them
(`build_top_k_mask`) is unchanged and still `n_kv × tokens` F16. The views meet ggml-vulkan's alignment and stride
rules for the indexer (offsets are multiples of whole rows).

**With the room.** The launcher sets NemoChonk's context cap to 64k and its NVMe prompt batch to 4096 (when no
`--nvme-ubatch` is given and the context is at most 64k), reserves 1.4 GiB (32k) or 2 GiB (64k) more at start for the
larger compute buffers, and adds the same to `--moe-cache-extra`, so the elastic cache can grow back by it once the
first prompt's buffers are released.

### Rev 40.2: giving back only what is needed

**The grow callback.** `ggml_gallocr_reserve_n` (reached from the scheduler when a graph does not fit its buffers,
after `ggml_backend_sched_synchronize`) now computes, before freeing anything, how much the buffers will grow
(sum over the buffers it reallocates of new − current size) and calls `galloc->grow_cb` with it. Measuring calls and
shared buffers do not call it. The context installs the callback when the room is on; the cache's `make_room` gives
back `low + step + bytes − MemAvailable` when that is positive: at once if no other context sharing the cache is
computing (after synchronizing every device), otherwise at that context's next ubatch. Growths under 16 MiB are
ignored (the monitor's low mark covers them). This replaces rev 40.1's give-back of the whole room before every
prompt: a short prompt after a release grows the buffers by what that prompt needs; a long prompt grows them ubatch
by ubatch as the context fills.

**Compaction.** The cache is an LRU over slots with frequency classes; a shrink to n slots retires [n, n_active),
which after a regrow holds the experts decoding loaded last. `el_compact` ranks the filled slots above the cut by
`decayed_crf` (uses, halved every 128 tokens) and the slots below it (empty = −1) the other way round, pairs them while
the upper one is worth more, copies the data of every pair in one `vkCmdCopyBuffer` per bank (and per scale bank),
then moves the keys: the lower slot's old expert leaves the cache, the upper slot is left empty for `shrink`.

**Growth ahead of time.** Committing a sparse block allocates `VkDeviceMemory`, which the driver clears, then binds
it. When the monitor decides to grow while a ubatch runs, `el_spare_plan` computes the blocks each bank buffer will
commit, the monitor releases its lock and calls `ggml_backend_vk_sparse_buffer_spare(buffer, n)` (allocation under a
global spare mutex, outside the device's queue), and only then sets the pending target; the commit takes spare blocks
of the full block size before allocating. Spares left over (a prompt came first, or less was needed) are freed on the
next monitor tick with no pending target, and by `make_room` first.

### Rev 40.1: what rev 40's board run showed about the prompt room

**Bank size.** The cache keeps one bank tensor per expert matrix of a group (NemoChonk: one group of 28 layers), sized
for every slot it may ever have. The decode graph reads a bank as one source tensor, and ggml-vulkan's `supports_op`
rejects sources larger than `maxStorageBufferRange` unless the shaders index with 64 bits (not on the BC-250's RADV).
Rev 40's 4 GiB of room capacity pushed the banks past it (balanced: 10.2 GiB of capacity), the expert ops went to
the CPU ("29 GPU + 29 CPU splits" in the scheduler timing) and decoding fell to 1.3–2 tok/s; the prompt graph, which
copies the experts it needs out of the cache, was unaffected. The 128k row's capacity (8.2 GiB) stayed below and its
graph was normal. The planner now caps the slots of each bank at `ggml_backend_vk_max_tensor_bytes` (and logs it),
for every cache, not only with the room: `--moe-cache-extra` could hit the same limit.

**Measuring the room.** Rev 40 took it from the first decode step after a release, which in the server is the
warm-up at an empty context, so the decode buffers looked almost free. Rev 40.1 sizes the decode graph at the full
context while reserving (`graph_reserve(..., sizes)` → `ggml_backend_sched_reserve_size`, no allocation) and logs
"compute buffers X MiB for prompts, Y MiB for decoding".

**Prompts.** After a release the prompt graph is allocated at the size of each ubatch, and later ubatches of a long
prompt need more as the context fills, up to the reserve. Rev 40 let the monitor grow the cache between them (+1.7 GiB
after the first ubatch of the 128k row) and gave back only `room · n_tokens/n_ubatch` before short prompts, while a
318-token ubatch took most of the room. Rev 40.1:
- before the first ubatch of a prompt, gives back the whole room if MemAvailable would otherwise fall under
  `low + step` (768 + 128 MiB);
- drops pending growth and does not grow while a prompt runs;
- restarts the monitor's "lowest while computing" samples after each release, so growth is judged on decoding alone.

### Rev 40: compute buffers and the prompt room

**What rev 39's board run showed.** ggml-alloc does not keep the buffers reserved at start: when a graph needs more
than a buffer holds, `ggml_gallocr_reserve_n` frees it and allocates exactly that graph's need, and a smaller graph
reuses the larger buffer. So the GPU compute buffers move with the work: balanced reserved 1472 MiB (the prompt
graph at n_ctx), held 907 MiB at exit; the 32k long-prompt row grew to 1592 MiB after its first 2048-token ubatch at
~9,500 tokens of context, and stayed there for the rest of the run. The launcher's reserve counts the prompt graph
in full, so while decoding ~0.6 GiB (32k) to ~1.6 GiB (128k, measured on the sandbox model) is reserved for nothing.

**The prompt room** (`--moe-prompt-room on`, sets `FLASHNEXT_PROMPT_ROOM=1`; opt-in then, the default for NemoChonk since rev 41):
1. The elastic cache is created with `room_cap` (4 GiB, `FLASHNEXT_PROMPT_ROOM_MAX_MIB`) of extra slot capacity:
   sparse buffers cost address space only. It starts at the planned size, and `el_cap` (what the monitor may grow
   to) stays at plan + `--moe-cache-extra` until the room is measured.
2. `begin_compute(who, backends, n_tokens, n_ubatch)` sees each ubatch before its graph is allocated. A ubatch of
   more than 8 tokens is a prompt ubatch. The first ubatch of at most 8 tokens after one returns `true`.
3. On `true` the context synchronizes and calls `ggml_backend_sched_release_buffers` (synchronize, reset,
   `ggml_gallocr_release_buffers`: free the vbuffers and bump the pool generation, refused for buffers shared with
   another context), and resets its graph-reuse state. The decode graph then allocates its own size (the scheduler's
   realloc path, as for any graph that outgrows its buffers). Vulkan's command buffer reuse notices destroyed
   buffers (`buffer_destroy_count`) and records again.
4. After that ubatch the context sums `ggml_backend_sched_get_buffer_size` over its backends and passes
   `prompt reserve − now` to `set_prompt_room`; `el_cap` becomes plan + extra + room (only ever raised).
5. The monitor grows the cache into it by its usual rule (MemAvailable above low + grow gap + step for 1 s).
6. Before each prompt ubatch the cache needs `room · min(1, n_tokens/n_ubatch)` back, less what earlier ubatches of
   the same prompt already got. If MemAvailable is below low + step + that, it shrinks by the difference right away
   when no other context sharing it is computing (after synchronizing every device), otherwise at the next
   `begin_compute`. The layer-major prompt path asks for a full ubatch.
7. The exit log adds "flashnext prompt room: R MiB, N shrinks before prompt ubatches, M compute buffer releases", and
   the "compute buffer size does not match expectation" warning is quiet when a release explains it.

Costs: one shrink before each prompt (whatever experts it evicts must be read again; the read-ahead and the warm
regrow take some of that), and one compute buffer reallocation per request. The output does not change: in the
sandbox the replies were identical with and without the release at the same slot capacity. (A different slot
capacity changes the order in which the experts are summed, which on the sandbox's random-weight models flips the
greedy replies; `--moe-cache-extra` does the same.)

### Rev 39: what rev 38.1's board run settled

**Measuring.** With substitution routing the cache contents steer the reply, and the cache size is planned from the
memory free at start, so two server rows of the same preset give different replies (rev 38.1: balanced against
balanced-noreuse, 0 of 2 identical) and different expert traffic: per-row speed moves by about ±10%. The KL runs
decode the same 2 × 512 tokens one at a time and are the speed comparison now (`kld_speed` in fn-bench.sh). The
rev 38.1 rows also ran without the USB copy: fn-bench.sh exports `LLAMA_ARG_MOE_MIRROR=off` so that only the rows
named -mirror read it, and none of the new rows did. The rev39 mode sets `auto` when a copy exists.

**Read-ahead per preset (NemoChonk, fixed text).**

| preset | read-ahead 0 | read-ahead 2 | 4 |
|---|---|---|---|
| quality-exact | 317.4 ms, KL 0.0350 | 310.5 ms, KL 0.0350 (same output), 97% used | |
| quality | 172.4 ms, KL 0.0803 | 161.0 ms, KL 0.0733, 98% used | (server) slower, 92% used |
| balanced | | 99.2 ms, KL 0.199 (the default) | 129.5 ms, 59% used |

In quality the KL improves because an expert that was guessed is "resident or in flight" for substitution routing, so
fewer router picks get replaced (displaced weight 15.5% → 13.1%). On Flash-Next the same change was slower (rev 38.1:
120.4 → 130.5 ms, 77% of the guesses used), so the default is per architecture: `common_flashnext_apply` sets 2 for
`nemochonk` when the preset has none and `--moe-read-ahead` was not given. `fast` gets it too (output-neutral there:
fast does no substitution).

**Sampling cost.** The rows with Studio's sampling spend 13.0 ms between tokens against 7.2 greedy; LLAMA_TOP_P_FULL_SORT
made no difference (12.9), so real NemoChonk logits rarely need more than the first 256 tokens and the cost is the
passes over the vocabulary. Rev 38's top-p made five: softmax (max, exp + sum, normalize), then the bucket sort's
histogram pass and its scatter pass, plus the sort of the top bucket(s). Rev 39 for more than 1024 candidates:
1. max logit;
2. `e = exp(l − max)` into `.p`, the sum, and per bucket (256 buckets of 1/8 logit below the max; everything 32 or more
   below shares the last) the summed `e` and the count;
3. walk the buckets down until their mass reaches `p · sum` (and `min_keep` tokens): every token in those buckets can
   be in the kept set and no other can; gather them, normalizing their `p`;
4. sort the gathered tokens by logit and cut at the cumulative p.
`-inf` logits land in the last bucket; a non-finite maximum falls back to the old code. Should float rounding leave
the sum short of p inside the gathered set, all of it is kept. Check against rev 38's code on 400 random cases
(vocabularies 1500–262,144, p 0.5–0.999, masked tokens): identical kept sets in 399, the other one token longer at a
92,572-token cut. Sandbox CPU (fn-tools sbench, Studio's chain): 3.6 → 2.0 ms when the head holds the mass, 18 → 4 ms
for flat logits.

**Left as they are.**
- Memory: balanced left 1.6–1.7 GiB free in the short rows, quality 1.1–1.2, but the long-prompt row went to 960 MiB,
  so the reserve stays.
- ubatch 2048: balanced at 1024 was slower (91.6 vs 84.1 ms); quality at 1024 was faster in its server row (126.6 vs
  157.6) with more memory left free (1651 vs 1183 MiB), but that row's replies are not comparable; prompts lose up to
  45% at 1024 (rev 32, Flash-Next).
- Command buffer reuse: −6 ms between layers, about −3% overall on NemoChonk, +3% on Flash-Next (the reads overlap less
  with recording, as rev 32 saw).

### Rev 38.1: b13539, NemoChonk's decode time

**Where a NemoChonk token goes** (rev 38's Studio logs, the "decode per token" line): balanced 95.4 ms = 57.4 waiting
for expert reads + 26.1 between layers + 10.6 between tokens; quality 143.8 = 105.4 + 26.6 + 10.4. The disk delivered
899–932 MiB/s (M.2 plus the USB copy). Per token balanced uploads ~47 MiB, quality ~99 MiB (3.19 MiB a miss). So both
presets are bound by the reads, and the ~37 ms of the rest are time when the disk has nothing to do unless the
read-ahead keeps it busy.

**Read-ahead.** Balanced predicts 2 experts of the next layer (NemoChonk routes from the block's shortcut; the
prediction reads the streams as they are at this layer's experts): 88% of the misses came from it, 91% of what it read
was used. But `fn_prefetcher` gave each queued tensor to one of 2 threads, which read it front to back in 256 KiB
pieces: at most 2 reads in flight, and never from the copy. The board's disk test (rev 28): the M.2 drive reaches 337 /
544 / 749 MiB/s at queue depth 1 / 2 / 4; the copy adds ~230. The miss path (6 threads + 2 on the copy) gets ~930.
Rev 38.1:
- entries keep a chunk counter; any idle thread claims the next 256 KiB chunk of the first entry that has one, so all
  threads work on the most urgent tensor first (4 threads, `FLASHNEXT_PREFETCH_THREADS`);
- `--moe-mirror` threads (as many as the miss path's, `FLASHNEXT_PREFETCH_MIRROR`) read chunks from the copy's O_DIRECT
  fd, but not when 2 or fewer unclaimed chunks remain (`FLASHNEXT_PREFETCH_TAIL`), so the slower drive does not finish
  a tensor late; a failed read from the copy is read again from the main drive and counts toward the 16 failures that
  switch the copy off;
- cancellation works per chunk (an entry that is no longer wanted stops at its next chunk); `wait()` returns the data
  once all chunks are in.
Outputs are unchanged (the routing sees queued entries as resident either way). Sandbox, split medium NemoChonk with
a copy on the same disk: KL 0.133601 for both, copy share 16.9% vs 4.4%.

Expected on the board: balanced spends ~2 ms a layer waiting for 0.5 misses (1.6 MiB). At ~950 instead of ~550 MiB/s
for the read-ahead's part this is the largest single gain available; the -pfold rows measure it. With read-ahead at
full speed, read-ahead in quality is worth trying again (rev 30 on Flash-Next: 134.6 vs 120.2 ms, slower, with 50% of
the guesses used; NemoChonk's guesses are better).

**Fused MoE kernels.** Upstream's `mul_mat_vec_moe.comp` (#33745) fuses the down projection, the routing weights and
the expert sum (MOE_DOWN_SUM) for up to 8 tokens; gate+up does not apply (NemoChonk's experts are up/relu²/down). The
pattern needs MUL_MAT_ID, MUL, the K views and K−1 ADDs as consecutive nodes. With substitution routing the routed
weights (`weights × route_scale`, from the slot lookup) were first expanded into the graph by the MUL, after the down
projection, so the chain was broken in balanced and quality. `build_moe_ffn` now expands the weights first when the
cache changes them. Perf logger (lavapipe): `MOE_DOWN_SUM` on all 640 down projections of the run, before only in
quality-exact.

**Sampling.** Studio sends top_k 0, top_p 0.95, min_p 0.01, temperature 0.7 for NemoChonk. The server's chain is
top-p, min-p, temperature, dist. `llama_sampler_top_p_apply` bucket-sorts the top 256 and, if their mass is below p,
sorted all 262,144 candidates. Rev 38.1 widens by 8× (2048, 16384, …), and sorts all at once when the sorted part holds
less than half of p: on the random-weight dry run (flat logits) widening step by step took 74 instead of 58 ms between
tokens. Sandbox (fn-tools sbench, synthetic logits with a 200-token head over N(0, 3)): head 22 or 19 above the tail
2.3–3 ms both ways; 17: 14.3–19 → 4.7–6.3; 15: 13.6–16.7 → 8.1–9.5; 12: 13.7–20 → 11.6–13.8; flat ~18 both. Flash-Next's
"between tokens" is ~4.5 ms with Qwen's top_k 20. The nc-balanced-studio rows measure it on the board.

**Command buffer reuse.** b13539's Vulkan backend captures each graph's command buffers after a warm-up and submits
them again while its nodes are unchanged (#34011); this replaces rev 32's GGML_VK_REPLAY. Each MoE layer is a split
(its own graph), and the cache's slot-map and expert uploads are flushed before a replay
(`ggml_vk_graph_flush_pending`, which runs the pre-submit hook). Upstream clears the add-rms partials with
`fillBuffer` now, the deferred CPU memset that spoiled every capture on the BC-250 in rev 32. Sandbox: 92.4% of 528
splits replayed (also with `GGML_VK_TEST_UMA=1`), replies identical with `--moe-gpu-replay off`. The exit log line is
"ggml_vulkan: flashnext GPU replay: N graphs, M replayed (P%)".

**Rebase notes (b13447 → b13539).** Patch 1 keeps our `llama-moe-cache.cpp` (upstream's #34577 only reorders its
own constructor). Patch 2: kept upstream's `pipeline_moe_vec` beside our pipelines, its `d_type` dmmv signature with our
workgroup override, its device-lost check with our perf-logger sync; dropped our replay structs and code. Upstream
split `test-backend-ops.cpp` into `tests/test-backend-ops/*.cpp`; our GLU skip went to `other.cpp`. Patch 3: Inkling's
SWA inputs keep our `mix_row` (upstream #35177 removed the same copies). Patches 4–6 applied cleanly.

### Rev 38: memory on b13447, NemoChonk's KV estimate, server slots

**What ran out.** On the board, rev 37's Flash-Next balanced, fast and balanced-replay rows were stopped by the test's
700 MiB watchdog during their first request. Rev 36 had 972 MiB left at the same point. b13447's compute buffers are
larger: GPU 1,335 → 1,447 MiB and host 133 → 153 MiB at batch 2048 and 32k. The NVMe reserve is now 2,816 MiB (was 2,560).

**NemoChonk's KV estimate.** The launcher reads per-layer arrays such as `head_count_kv` as their largest entry, and
learns about layers without a KV cache from `<arch>.attention.recurrent_layers`. Mainline's NemoChonk GGUFs have no
such key; they mark the GDP layers with `head_count_kv` 0. So the KV and the indexer keys were counted for 40 layers
instead of 8, and the board run left 1.6–2.3 GiB unused. Layers with `head_count_kv` 0 now count as recurrent when that
key is missing.

**Server slots.** `llama-server` without `--parallel` opens 4 slots with a unified KV cache. A vision projector keeps it
at 1, which is why Flash-Next in Studio always had one. NemoChonk, which Studio starts without a projector, got 4. Each
slot keeps its own context checkpoints and recurrent state (RS buffer 217 MiB instead of 54). Studio's side requests
then ran in other slots, re-read their prompts through the expert cache, and batched several tokens per ubatch, where
substitution routing does not apply. In NVMe mode the launcher now sets 1 slot when the count was left to auto. The
server records that before it applies its own auto value (`params.flashnext.parallel_auto`).

**Layer-major windows.** With `ggml_backend_sched_set_keep_host_copies`, the device copies of host experts are inputs
and outputs of the window graphs, so ggml-alloc never reuses them within a window. A window of N layers therefore holds
the copies of N layers at once. Flash-Next with 4-layer windows went down to 448 MiB free (rev 34's 2-layer windows:
628). The windows are now one layer wide (`FLASHNEXT_LAYER_MAJOR_WIDE=1` keeps N). The elastic cache can only shrink in
`begin_compute`, and one layer-major `llama_decode` call takes the whole logical batch (~70 s for 8,192 tokens), so
layer-major prompts keep 384 MiB more free.

**Staging.** `sched_copy_experts` uploads each run of consecutive uncached experts as one piece. `run_uploads` sized the
pinned staging buffer for the largest piece, and `get_staging` grew it by doubling. With NemoChonk's 3.2 MiB experts,
a prompt run of a few hundred could take the buffer far past 256 MiB, and it never shrank. Pieces are now at most
64 MiB, the doubling stops at 256 MiB, and the growth is logged at info level.

### Rev 37: the layer-major stale copies, b13447, NemoChonk

**The stale copies.** In layer-major prompts, the ubatches of one window run one after another through graphs of
the same layers. `sched_copy_experts` keeps, per host expert tensor, which experts its device copy already holds
(`copy_experts.keep`), and skips copying them again. A kept entry was valid while the copy had the same `data`
pointer and the same `ggml_backend_buffer_t`. When the compute buffer grew in the middle of a window (the attention
of later ubatches sees more cells), ggml-alloc freed it and allocated a larger one. The new buffer object got the
address of the freed one, and Vulkan buffers all start at the same fake base (0x1000), so the check passed and the
experts in the new, zeroed buffer were skipped. On the board (rev 36): KL 0.126 against token-major prompts, 0 with
`FLASHNEXT_LM_SKIP=0`. In the sandbox, `FLASHNEXT_LM_VERIFY=1` (read back every skipped expert, compare with the
host copy) found them: all in the last window, right after the buffer grew from 104,989,456 to 107,151,360 bytes.
The kept entries are now also keyed on the buffer size; ggml-alloc only reallocates to grow, so a new buffer always
has another size.

**b13447.** The MoE cache upstream gained a CPU share computed within the graph, per-device binding and bank dedup
for looped layers. This project's cache replaces it, as before; upstream callers keep `llama_get_memory_available`
and get 0 from `llama_model_moe_cache_borrow_n_tokens`. `--moe-cache-fit` stays for regular mode and is ignored in
NVMe mode. On an iGPU it subtracts all host weights from the device's free memory, so for Flash-Next or NemoChonk on
the BC-250 the room is negative and it changes nothing.

**NemoChonk.** 40 blocks: 32 GDP (Gated DeltaProduct, 3 Householder steps) linear-attention layers, 8 NoPE MQA layers
with a DSA indexer (top-2048), 28 latent MoE layers (512 experts, top-10, latent 768, normalized sigmoid with a
score-space bias, x3.16), 4 dense FFN layers, and a 3-stream wide residual. The routed experts read a "shortcut": a
read of the streams at the start of the block, before the mixer. So the MoE input of a layer is not the router's input.
- Substitution routing reads the candidates from the router logits the model passes in (`probs_in`).
- The read-ahead applies layer il+1's router to `read(hc_moe_read[il+1], ffn_pre_exp_norm[il+1])` of the streams as
  they are at layer il's experts (after its attention write). Only layer il's FFN write and layer il+1's attention
  write are missing from it. The random test model served 90-96% of its decode misses from the read-ahead.
- Layer-major windows carry the 3 streams (F32, 3 x n_embd per token).
- The launcher keeps the experts in the mapping (`no_extra_bufts`): MXFP4 would get a CPU repack buffer of the whole
  expert set.

### Rev 36: memory in long Studio sessions, Inkling-2 on the host side, layer-major KV views

**What Studio adds.** Studio passes `--ctx-checkpoints 9` (`resolve_ctx_checkpoints` in its
`llama_cpp.py`, from its own host budget), `-ctk q8_0 -ctv q8_0` and, for models with a
projector, `--mmproj`.
- `shared_limits()` used to lower only the upstream default (32) of the checkpoints; it now lowers
  any value above 2, unless `FLASHNEXT_CTX_CHECKPOINTS` is set.
- The projector is counted as file size + 288 MiB: in `used` in NVMe mode, and in both checks of
  the regular-mode decision.
- The 1024-token prompt batch above 32k now depends on `kv_bpe > 1.5` (an F16 KV) instead of the
  launcher's own q8_0 flag.

**Regular mode, host side.** On shared memory `fits()` also needs `host_fits()`. That sums:
- the GPU weights, the KV cache and the input embeddings (`bytes_host`);
- 192 MiB + ctx × ubatch × 14 bytes of compute buffers (measured at 64k: 371 + 206 MiB);
- the projector;
- 2 checkpoints, each the KV of the sliding window at full layer count, or 128 MiB for recurrent
  hybrids;
- the prompt cache (256 MiB unless `--cache-ram` is given);
- 512 MiB.

The sum must fit in MemAvailable. The regular branch for "weights fit, context does not" now
also runs without `-c`.

**Layer-major KV views.** `llama_kv_cache_context::lm_select(i)` restores ubatch i's `n_kv` and
`n_kv_rows` again and sets `kv->lm_pos_cap`. While it is set, `get_kv_rows_slices()` gives each
slice `p_max` (the largest position of its tokens), and `get_seq_cells()` skips cells above it.
The rows list is then the one the ubatch had at apply time.
- A new kv-cache context clears the flag.
- Rev 34 used the final state's sizes instead. Because the later cells are causally masked, that
  is exact in theory, and on lavapipe; on the board it gave KL 0.126 against token-major.
- The cause on the board is not known: possibly the fully masked blocks in the attention kernels.
  The test also runs `FLASHNEXT_LM_SKIP=0` to rule out the copy skipping.

### Rev 35: the mode decision for sliding-window models, contexts above 64k, b13358

**Inkling-2-Mini in NVMe mode.** `kv_bytes()` in `common/flashnext.cpp` multiplied the KV size per token and layer by
every layer and the full context, apart from hybrid models with a `full_attention_interval`. Inkling-2-Mini
(`inkling2_loop`) has 24 layers and 8 KV heads of 128 dimensions (4 KiB per token per layer in F16):
- The loop core, layers 6 to 17, runs 3 times. llama.cpp gives each pass its own cache slot, so 48 slots.
- Of the 48, the 8 with full attention keep the whole context. The 40 sliding-window layers keep 1,024 tokens
  (`sliding_window_pattern`: 5 sliding, 1 full).
- At 32k the old estimate was 3 GiB (24 × 32k × 4 KiB), at 64k 6 GiB. The real KV is 1.2 and 2.2 GiB.
- Auto mode compares weights (9.8 GiB) + KV + 1.5 GiB with the free device memory (13.4 GiB), so already at 32k it
  chose NVMe mode: the experts streamed from the disk, and the balanced preset capped the context at 32768.

Now the scan reads the window, the pattern (a bool array, or a period as llama's `set_swa_pattern`) and the loop
keys. A sliding-window layer counts min(context, window + ubatch rounded up to 256) cells, and a loop-core layer
counts once per pass.

**Regular mode when only the weights fit.** The auto decision now runs before any NVMe-mode sizing:
- weights + KV at the requested context + 1.5 GiB fit: regular mode, as before;
- else, with an explicit `-c`, the weights and an 8k context fit: regular mode, with a q8_0 KV cache if that makes
  the context fit (and the user set no KV type, flash attention is not off, and the head sizes divide by 32);
  otherwise with the largest context that fits (a binary search, rounded to 1024) and a warning;
- else NVMe mode.

For Inkling-2-Mini with 13,770 MiB free: 32k regular with F16 KV, 64k regular with q8_0, 128k regular with q8_0 at
125,952 tokens.

**Contexts above 64k in NVMe mode.** `ctx_lift`: no `--nvme-ctx-cap`, a preset cap, and `-c` > 65536 and above the
cap. Then the context is the request (at most the trained context) instead of the cap. After the expert cache is
sized, if it is below `min(FLASHNEXT_MIN_CACHE_MIB, all experts)`:
- the context's cost is the KV cache (+ the MTP layer's), the attention mask beyond 2048 × 32k, the indexer keys and
  256 MiB per 32k past 32k;
- a binary search finds the largest context ≥ the cap whose cost keeps the floor.

Flash-Next balanced, sandbox estimate with 13,770 MiB free and no host cap:
- -c 65536: 32768 tokens, 7,137 MiB cache;
- quality at 64k: 6,249 MiB;
- -c 131072: 131072 tokens, 4,473 MiB;
- -c 262144: 176128 tokens, 3,092 MiB.

The board's host cap makes all of them smaller.

**Base b13358.**
- The first patch reverts #33473 (prefill scratch buffers as extra MoE cache in decode). It reworked
  `llama-moe-cache.cpp` around upstream's in-graph lookup, which these patches replace.
- From #34635 the cache keeps `required()` (the context refuses experts in non-host CPU buffers without a cache).
  Such layers are not cached here: the predicate is "CPU weight and host buffer".
- The Vulkan shaders compile on demand through a bundled Shaderc (#33639). `ggml_pipeline_request_descriptor_sets`
  compiles a pipeline the first time it is requested, so the flashnext ops needed no change.
- #34202 lets a draft context allocate its graphs in its target's compute buffers, which takes the MTP head's
  570 MiB GPU compute buffer out of the extra memory it needs.

### Rev 34: CPU boost, one wait per layer, and three ideas from tandem.cpp

Board results (2026-12-15) are in the CHANGELOG. In short:
- the CPU boost gave −11% (balanced) and −4.5% (quality) ms per token;
- one wait per layer −1%;
- warm start: 8.5 → 14.0 tok/s for the first reply;
- layer-major (1-layer windows) +35–49% prompt speed on 9,500 tokens; 2-layer windows ran out of memory.

**One wait per MoE layer.** `copy()` (`src/llama-moe-cache.cpp`) reads up to four tensors for
each MoE layer:
- the selection;
- the read-ahead prediction (balanced);
- the routing candidates and their weights (substitution routing).

Before, only the selection went through `get_async` plus one synchronize. The rest were
`ggml_backend_tensor_get` calls, and on Vulkan with a destination in plain memory each of
them is a submit and a wait (`ggml_vk_buffer_read` → submit_sync). All four now go into a
per-device pinned buffer of 256 KiB (192 KiB of readbacks, then the slot map) with
`get_async`, followed by one `ggml_backend_synchronize`. The slot map of a layer without
misses is uploaded from the same buffer, followed by `ggml_backend_vk_record_barrier`; before,
it was a synchronous upload from plain memory.

**CPU boost.** `sched_setattr(0, {SCHED_FLAG_KEEP_ALL | SCHED_FLAG_UTIL_CLAMP_MIN,
util_min = 1024})` in `common_flashnext_apply`, before the model loads, so the I/O pool, the
threadpool and the server's threads inherit it. schedutil takes the clamp into account when
it picks a frequency, so the per-layer bursts between GPU and disk waits run at full clock.
The `performance` governor measured 10–14% on the board.

**Warm start.**
- **Saving:** the cache's active slots are written as `FNHOT1 <n_layer> <rows>` followed by
  `layer expert crf` lines. This happens at exit and every 2048 decode layer calls if a
  minute has passed. The write goes to a temporary file, then a rename.
- **Loading** (`--moe-warm on`): the context reads the list when it is created (the target
  context only).
  - Rows are sorted by CRF, and each group takes as many as it has free slots.
  - For each layer, `plan()` runs with the ids as single-expert tokens.
  - The uploads go through the staged I/O path, while the elastic cache is marked busy.
  - The log line: "warm start: N experts (X MiB) of M in the hot list loaded in T s".

**Layer-major prompts** (ported from tandem.cpp, MIT):
- `llama_context::decode_layer_major` applies every ubatch of a long prompt to the memory
  first. The memory context's `lm_save(i)` keeps what ubatch i's graph inputs read:
  - the KV cache: n_kv and n_kv_rows;
  - recurrent: head, n, rs_z, the cells' src0 and rs_rep, and the pending rollback indices;
  - hybrid-idx: the k-pool state and layout.
- Then, for each window of N layers and for each ubatch, `lm_select(i)` runs and the
  window's graph is built. The graph params' il0/il1/carry make the builder build only
  layers [il0, il1). It takes the residual stream from `carry_in()` and hands it on with
  `carry_out()`: pinned host copies, read back after each window graph.
- The last window extracts logits, sampler outputs and the MTP hidden state as the
  token-major loop does.
- **Expert copies:** a window's host-weight copies are flagged input and output while
  layer-major runs (`ggml_backend_sched_set_keep_host_copies`), so ggml-alloc neither frees
  nor moves them within or between the window's graphs. `sched_copy_experts` remembers,
  per weight, which experts the copy already holds (and at which address), and copies only
  the new ones.
- **Batch size:** the server passes one logical batch per `llama_decode`, by default 2048
  tokens, which is one ubatch. With layer-major on, `common_flashnext_apply` raises it to 4
  ubatches (capped by the context) when it is not already larger. The reserve gains
  n_batch × n_embd × hc × 4 bytes for the carries (hc = 4 for qwen4exp). The server still cuts
  a prompt before its last ubatch + 4 tokens (context checkpoints), so that tail is token-major.
- **KV sizes:** `lm_select(i)` sets n_kv and the kv_rows count from the final state, not
  from ubatch i's apply. The kv_rows lists are built from the cells as they are when the
  window runs, so they include the later ubatches' cells (causally masked).
- **Fallback:** a memory type without support, or another architecture, falls back to
  token-major.
- **Inputs:** a window without attention or recurrent layers leaves the inputs of the other
  kind unallocated, so `set_input` checks for a buffer.

**MTP head in a separate file.** `common_flashnext_resolve_mtp` runs right after argument
parsing, because the server decides whether to load a draft model before the launcher runs.
- It sets draft-mtp, the draft model path and n_max 2, and the draft's KV type to the
  target's.
- `common_flashnext_apply` adds the head's size, minus its input embeddings (on the CPU),
  plus 256 MiB of compute buffer, to the dense part. That size is taken from the expert
  cache.
- `auto` searches for an MTP-only GGUF (`nextn_predict_layers` > 0, no `blk.0.`) of the
  model's architecture.

### Rev 32: limits for substitution routing, GPU replay (experimental)

Rev 30 on the board: quality with substitution routing (B = 1) took 120 ms per token
at KL 0.188, quality-exact 239 ms at KL 0.102. In between, two limits:

- `--moe-route-cap F`: per token and layer, the displaced router weight stays under
  F × the kept weight. Pairs go from the weakest kept expert up, so the cap stops at the
  first pair that would cross it.
- `--moe-route-protect N`: the top N ranks are never displaced; they carry most of the
  weight.

**GPU replay.** A decode step of Flash-Next is ~49 GPU submissions, one per MoE layer: the
slot map lookup reads a host tensor, which splits the graph. Rev 30's breakdown had ~42–44
ms per token "between layers", of which the CPU recording and submitting ~27 ms.
`--moe-gpu-replay on`:

- **Signature.** Each graph gets a signature: per node the op, the op parameters, the type,
  flags, shapes, strides, data address and buffer, and its sources (node index, or the
  same fields for a leaf). The graph object itself may be rebuilt for every token.
- **Capture.** A graph seen the second time is captured: its command buffers come from a
  pool of its own, without one-time-submit (simultaneous use), and its descriptor sets
  from pools of its own, so no later recording can rewrite them. A full barrier starts it.
  Whatever the MoE cache recorded before the graph (expert uploads) is submitted first.
  A capture is dropped, and its graph not tried again, if it waited for the GPU halfway,
  used host staging copies, or left work unsubmitted.
- **Replay.** On a match the same command buffers are submitted with the same fences
  (the almost-ready fence included), and the next recording starts with a full barrier.
- **Invalidation.** Every capture is dropped when any device buffer is freed (the device's
  buffer destroy count), and the least recently used one goes when 160 are kept. The
  attention layers' graphs change every 256 tokens (KV view length), so they are captured
  again.
- **Log.** At exit and every 16384 graphs: graphs, replayed, captured, spoiled, dropped,
  evicted.

In the sandbox (software Vulkan, test MoE): 92% of the decode graphs replayed, and the KL
divergence and greedy replies matched the runs without it exactly.

**Rev 32.1.** On the BC-250, rev 32 spoiled every capture (282 graphs, 0 replayed). The
BC-250 is an integrated GPU (`device->uma`), so `ggml_vk_buffer_memset_async` on a
host-visible buffer becomes a deferred CPU memset run at submit time. Every graph clears
the RMS-norm partial sums that way.

- A capture keeps each submit's memsets and staging copies (`vk_replay_submit.memsets`,
  `.memcpys`) and runs them again before each replayed submit, as the recorded path does.
  Copies back to the host still spoil it.
- A graph whose last nodes record nothing leaves its commands in an open context. The
  capture now submits that context itself.
- The log line counts the reasons a capture was spoiled: wait, host copy, other context,
  left open, empty, buffers freed.
- `GGML_VK_TEST_UMA=1` makes a non-integrated device take the UMA paths. With it, the
  sandbox reproduced the board's 0% and, after the fix, replayed 97% with an identical KL
  table and greedy replies.

### Rev 28 on the board, and rev 29.1

The first board run of `fn-rev28-test.sh` read **0%** from the copy. The model came from the
Hugging Face cache, where `snapshots/<rev>/<name>.gguf` is a link to `blobs/<sha256>`, and
rev 28 looked for `DIR/<sha256>`. Its mirror rows only show the run-to-run spread: balanced
8.7–10.8 tok/s against 9.3–9.9. The KL divergence was identical with and without the copy
(0.265703). Rev 29.1 looks the copy up by the name the model was opened with.

The disk test was valid. The USB copy was an NVMe SSD in a 10 Gbit enclosure, formatted NTFS.

| drive | 1 in flight | 2 | 4 | 8 |
|---|---|---|---|---|
| M.2 (A) | 337 MiB/s | 544 | 749 | 762 |
| USB copy (B) | 161 MiB/s | 195 | 220 | 235 |

Both at once: up to 981 MiB/s, 1.29× A alone. The byte-for-byte check streamed about
185 MiB/s from the copy. That is far below a 5 Gbit USB link (~400 MiB/s). The copy barely
scales with requests in flight, which points at the file system (NTFS through ntfs-3g is
FUSE) or a usb-storage (non-UAS) link. Next: the same test with the copy on ext4.

**Mode decision** (`common/flashnext.cpp`): reads the GGUF header (all shards),
sums the routed-expert tensors, estimates the KV cache, and compares with the
GPU's free memory before the model is loaded.

## Inkling-2-Mini

Regular mode, plus one change from PreonStar's playbook: the SITU activation of
Inkling-2's experts is one fused op (`ggml_situ`, CPU and Vulkan) instead of
nine separate element-wise ops per layer, which saves ~430 GPU dispatches per
decoded token. `LLAMA_ARG_SITU_FUSED=0` brings back the unfused graph for A/B
(measured: +2% decode, +4% prompt).

The rev 5 profile showed that decoding is limited by the number of GPU dispatches
(4,799 per token, ~100 per layer; the MoE mat-vecs are only 20% of the GPU time),
so rev 6 cuts about 1,050 of them:

- each short convolution (4 per layer) with its per-token taps, residual and
  scale is one op (`ggml_ssm_conv_res`, CPU and Vulkan): 3 dispatches down to 1,
  and 15 down to 1 on the K and V convolutions of the full-attention layers.
  `LLAMA_ARG_CONV_FUSED=0` turns it off.
- the depth-attention mixes write their result as rows, so the Q/K/V inputs and
  the loop messages are views instead of copies (~240 copies per token).
  Since rev 7 only for decoding: for prompt batches the swapped matmul was 5%
  slower. Upstream uses this layout for both since b13666 (#35255), so rev 42
  dropped the switch for it.

Measured in rev 6: decode 46.0 → 49.2 tok/s (+7%; the convolutions +6%, the
mixes +1%), dispatches per token 4,799 → 4,040, about 1.9 µs saved per removed
dispatch.

Rev 7 also fuses the tail of each loop controller (4 per looped layer): tanh,
tanh, mul, sub, mul and add become one op (`ggml_loop_gate`), ~480 fewer
dispatches per token. `LLAMA_ARG_GATE_FUSED=0` turns it off.

Measured in rev 7: decode 45.8 → 49.9 tok/s against the rev 5 graph (+9.1%),
46.9 vs 43.3 at depth 4096, prompt 421 vs 416; 3,560 dispatches per token.

Rev 8 submits up to 1,000 graph nodes per Vulkan submit on gfx1013 instead of
upstream's 100 (rev 7 measured +0.9% and +1.2% decode; matmul-heavy graphs still
split on their FLOP count). `GGML_VK_MAX_NODES_PER_SUBMIT=100` restores upstream's.

Rev 9 measured on the board (2026-12-07, tg128, two passes each):

| graph | decode tok/s | at depth 4096 |
|---|---|---|
| rev 9 (all on) | 54.34 / 54.35 | 50.84 |
| compute-only barriers off | 54.31 / 54.43 | |
| decode convolution split off | 52.01 / 52.15 | |
| rev 8 graph (both off; controllers fused) | 52.05 / 52.07 | 48.78 |

- **Decode convolutions without the concat and the state copy** (+4.4%): the op
  reads the saved state and the new input directly and writes the shifted state
  itself, 3 dispatches down to 1 (192 per token). Bit-identical to the rev 7 op on
  the board (same KL divergence to every digit). `LLAMA_ARG_CONV_SPLIT=0` turns it off.
- **Loop controllers as 2 ops instead of 6** for decoding (96 per token): the two
  norms and the down-projection in one, the two up-projections and the gate in the
  other. Not yet measured on its own (rev 8's row above already had it); rev 10's
  profile has a `ctrl-off` row. `LLAMA_ARG_CTRL_FUSED=0` turns it off.
- **Compute-only barriers** made no difference on this Mesa (54.3 either way), so
  since rev 10 they are opt-in: `GGML_VK_NARROW_BARRIERS=1`.

Rev 10 measured the controllers on their own (tg128, two passes): all on 54.36 /
54.41, controllers off 52.97 / 52.99 (+2.6%), convolution split off 52.08 / 52.11
(+4.4%), both off (rev 8 graph) 50.99 / 50.95; at depth 4096 50.68 vs 47.80.
Rev 7 → rev 10: 49.9 → 54.4 tok/s decode (+9%), prompt unchanged (423). 2,792
GPU dispatches and 1,881 barriers per token. The controllers' KL divergence alone
is 0.00015.

The same run timed 1-thread decoding at 15.6 ms per token, against 18.4 ms
(54.4 tok/s) with llama-bench's default thread count. The BC-250's CPU and GPU
share one power budget, so spinning CPU threads may cost GPU clock; rev 11's
`fn-profile.sh` measures `-t 1` and `--poll 0` directly before anything changes.


Rev 11 measured the CPU thread settings: 1 thread, no polling and both together
all decode at 53.9–54.4 tok/s, the same as the default, so nothing changes there.

Rev 12 (measured: decode 55.68 / 56.58 vs 53.62 / 54.48 tok/s with it off, +3.8%;
prompt 428–432 vs 423; at depth 4096 52.71 vs 50.88; 2,536 dispatches and 1,718
barriers per token; KL divergence alone 0.00003) fuses the clip of Q, K and the
relative-position projection (multiply by
the clip weight, L2 norm, scale, and on the full-attention layers the log-length
factor tau): about 400 dispatches per token become 144 (`ggml_l2_norm_clip`, CPU
and Vulkan; `LLAMA_ARG_CLIP_FUSED=0` turns it off). Matches the unfused graph to
float rounding on random test models (CPU bit-identical for prompt batches).

Rev 13 measured the same (55.98 / 56.55 vs 54.29 / 54.30 tok/s clip off; KL
divergence of everything together 0.00226, the rounding control 0.0022).

Rev 14 fuses the depth mixes for decoding (`ggml_depth_mix`, CPU and Vulkan):
each of the ~120 mixes per token was rms_norm, concat, a scores mat-vec,
soft_max, a transpose copy and the weighted-sum mat-vec, six dependent
dispatches; now it is one, which normalizes the current state, scores every
state against the queries, takes the softmax and writes the weighted sums. About
600 fewer dispatches and barriers per token (expected ~1,950 dispatches).

Measured in rev 14: dispatches 2,536 → 1,962 and barriers 1,718 → 1,356 as planned,
but decode **7% slower** (52.46 / 52.52 vs 56.61 / 56.61 tok/s; at depth 4096 49.30
vs 52.94). The op ran one workgroup per query, so 1–3 workgroups on a 24-CU GPU did
all the reading serially: ~60 µs per mix in the perf logger, more than the six ops
and their barriers together. So since rev 15 the mix is split into two well-spread
ops (`ggml_depth_mix_scores`: one workgroup per state and query;
`ggml_depth_mix_apply`: one thread per output, each taking the softmax of its
query's scores itself), 6 dispatches down to 2. Op tests: within float rounding
(≤ 6e-7) of the unfused ops on CPU and Vulkan, 1 to 41 states.

Rev 15 measured it: **61.15 / 61.20 vs 56.58 / 56.52 tok/s (+8%)**, at depth 4096
56.50 vs 52.76 (+7%), prompt unchanged (432); 2,082 dispatches per token. KL
divergence against the unfused graph 0.00271 vs 0.00226 for the default, same top
token 97.9% vs 98.2%, perplexity ratio 1.0043 vs 1.0047: within this model's
rounding sensitivity. So since rev 16 it is **on by default**;
`LLAMA_ARG_MIX_FUSED=0` turns it off. Since rev 7 that is 49.9 → 61.2 tok/s.

Rev 18 added two more for Inkling decoding (below). Measured on the board, both
together **lost 4%**: 58.9 tok/s against 61.2 for the rev 17 graph. The batched
mat-vec for the relative bias alone: 57.6, because the mat-vec shader took 26 µs for
its 24 tiny mat-vecs where the general matmul took 12.4. The norm fusion alone:
61.0, neutral; its shader had every thread recompute all the softmax weights and
the mean square. So since rev 19 both were off by default,
and rev 42 removed them.

Rev 18's two changes:

- **The norm after a mix is done by the mix.** Every mix in a layer without loop
  messages is followed by an rms_norm with a weight (Q/K/V input norms, the SWA
  attention norm, the FFN norm, the output norm), one dispatch and one barrier
  each. `ggml_depth_mix_norm` folds it into the mix: the scores op also takes the
  dot products between the states (a few extra workgroups), so the mix op knows
  each mixed row's mean square from the softmax weights before it writes the row,
  and writes it normalized and scaled.
- **The relative-position bias as a batched mat-vec.** Each full-attention layer
  multiplied its 24 heads' R vectors by the shared bias weight as one 24-column
  matmul, which went through the general matmul shader (48 × 12.4 µs per token)
  and its f16 staging; as 24 batched f32 mat-vecs it is exact to f32 (6e-8 against
  a double reference, the old path 3e-4).
- The depth-mix scores op uses subgroup reductions where the device runs full
  subgroups, as llama.cpp's own rms_norm does.

Op tests: the normed mix against mix + rms_norm + mul within 5e-7 on CPU and
Vulkan (1–41 states, 1–3 queries). `fn-profile.sh` compares rev 18 with the rev 17
graph and each change alone. The single-row rms_norm itself (7 µs for 2,304
values) is not worth tuning: it already uses subgroup reductions and picks its
workgroup size by row length; what costs is one workgroup making two passes, a
latency floor that only removing the op avoids, as above.

Rev 12 also has knobs for the mat-vec kernels, for tuning on the BC-250 (they
affect every model, Qwen3.8-27B and Inkling's dense layers alike):
`GGML_VK_RM_KQ`, `GGML_VK_RM_IQ`, `GGML_VK_RM_STDQ` (rows per workgroup for
K-quants, i-quants and legacy quants; defaults 2, 4, 1) and `GGML_VK_DMMV_WG=large`
(four subgroups per workgroup instead of one). `fn-bench.sh dmmv MODEL` sweeps
them. Measured in rev 12 on the 27B (tg128, two passes): the defaults are best
(22.98 / 22.90 tok/s); 4 K-quant rows, 8 i-quant rows or 2 legacy-quant rows tie
(22.8–22.9), 1 K-quant row 22.6, 2 i-quant rows 20.0, the large workgroup 18.9.
Inkling is within its noise for all but the large workgroup (41 vs 54–56). So the
defaults stay: on this GPU the generic mat-vec shaders are at their best layout,
and more would take new kernels.

### Same output?

On random test models (CPU and Vulkan) the fused convolution, SITU and gate ops
match the unfused graph to float rounding (1e-7). The direct mix is more exact
than the old path: that ran through Vulkan's matmul shader, which stages f32
inputs as f16 on GPUs with fp16 support (3.5e-4–7e-4 relative error, measured),
while the new one is an f32 mat-vec.

On the real model the fused ops measure a mean KL divergence of ~0.002 against
the unfused graph (top token the same ~98% of the time). Rev 9 settled where that
comes from: the unfused graph with only upstream's own Vulkan fusions turned off
(`GGML_VK_DISABLE_FUSION=1`, nothing of ours involved) moves the output by the same
amount (0.0022). Any change of rounding order does; this model (a looped MoE, where
a tiny difference can flip a routed expert) amplifies it. The fused ops are not
less accurate: in op tests they are as close to the CPU reference as the unfused
GPU graph or closer.

`llama-fn-dump` (in this folder) decodes 24 tokens one at a time and writes each
layer's convolution output, routed experts, SITU output and layer output;
`fn-dump-compare.py` shows where two runs first differ. `FN_PROFILE_DUMPS=1
./fn-profile.sh ...` runs it on the GPU and the CPU.

## Measuring on the board

Everything in one go (about 45–60 minutes), from this folder:

    ./fn-all.sh

It finds Inkling-2-Mini, Qwen3.8 Flash-Next and Qwen3.8-27B under
`~/.cache/huggingface`, `~/models` and `~/Models` (or set `INKLING=`, `FLASHNEXT=`,
`DENSE=` to the `.gguf` paths; `SKIP="dense"` leaves a step out), runs
`fn-profile.sh` on Inkling, `fn-bench.sh flashnext` and `fn-bench.sh dense-quick`
on the 27B, logs
the free memory every 5 s, and packs all results into `fn-all-<date>.tar.gz`.

### Memory on the BC-250

The GPU allocates from the same 16 GB as Linux, and that memory is not counted in
a process's RSS. When it runs out, the kernel's OOM killer sees a llama process
of a few MB and kills the desktop instead (it did on 2026-12-06: plasmashell,
kwin, Xwayland, ...). So:

- llama-server keeps a prompt cache in system RAM (default up to 8 GiB, ~240 MiB
  per Flash-Next prompt) and context checkpoints (~110 MiB each). Rev 11's server
  ran out of memory after two requests because of it, and rev 12's 512 MiB limit
  still did. Since rev 13, on a GPU that shares the system RAM, NVMe mode has no
  prompt cache and 2 checkpoints (the slot keeps its own state, so continuing a
  chat is not affected; switching between chats reprocesses the prompt), and the
  expert cache leaves 768 MiB plus any `--cache-ram` you set for the process.
  Other models get 1 GiB of prompt cache and 8 checkpoints. `--cache-ram` /
  `--ctx-checkpoints` override;
- the kernel cannot see which process holds that memory (on 2026-12-07 it killed
  the scripts' own shells and then the desktop while the llama process kept its
  memory), so the fn-*.sh scripts run a watchdog that kills this folder's llama
  processes when free memory drops below 700 MiB (`FN_MIN_FREE_MIB`), and log it;
- they also mark their processes as the first to be killed (`oom_score_adj`
  1000) and wait before each run until the previous run's GPU memory is back;
- CPU runs (`-ngl 0`) of a model need `-dev none --no-host --no-repack` on this
  board: otherwise llama.cpp puts the CPU weights in the GPU's pinned host memory
  (10.6 GiB for Inkling that Linux cannot reclaim), which is what ran out on
  2026-12-07;
- the NVMe-mode server was OOM-killed twice while loading (rev 7 fast, rev 10
  quality), both times with ~3.2 GiB of the dense weights' pages still mapped after
  their upload to the GPU. Since rev 11 the loader releases those pages right after
  each upload on shared-memory GPUs (log: `released ... MiB of uploaded weights`;
  `FLASHNEXT_DROP_UPLOADED=0|1` overrides). Rev 8.1–10 instead kept 1 GiB more free,
  which shrank the expert cache from ~6.6 to ~5.1 GiB and cost ~25% of balanced
  decode (3.0–3.5 vs 4.2–5.0 tok/s), so that extra margin is 0 again
  (`FLASHNEXT_HOST_RESERVE_MIB` to set one). The cache is still capped by what Linux
  reports as available (`MemAvailable`), and `FLASHNEXT_SHARED_MEM=0|1` overrides the
  shared-memory detection;
- rev 13's quality preset (64k context) went down to 741 MiB free, 560 MiB less
  than balanced: the cache sizing did not count the attention indexer's keys
  (192 MiB per 32k tokens on Flash-Next) and other buffers that grow with the
  context. Since rev 14, above 32k tokens it keeps those free too (quality's
  expert cache 5.0 instead of 5.6 GiB, lowest free memory measured 1.2 GiB);
  fast and balanced are unchanged;
- close the browser and Unsloth Studio's loaded model before benchmarking, or
  run from a text console (Ctrl+Alt+F3).

### Single steps


`fn-bench.sh` (in this folder):

    ./fn-bench.sh flashnext ~/models/Qwen3.8-Flash-Next-...-00001-of-0000N.gguf
    ./fn-bench.sh quality   ~/models/Qwen3.8-Flash-Next-...gguf wiki.test.raw
    ./fn-bench.sh dense     ~/models/Qwen3.8-27B-...gguf
    ./fn-bench.sh dmmv      ~/models/Qwen3.8-27B-...gguf    # mat-vec tuning sweep

`flashnext` mode runs the defaults (O_DIRECT, prompt batch 2048): balanced, with
1 and 3 predicted experts, a ~1500-token prompt, and the fast and quality presets. A server that exits during
loading is recorded as a FAILED row with its exit code (137: killed, e.g. out of memory). Logs are written with `-lv 4` so they include the
cache hit rate, the I/O throughput, and for decode the time per layer spent
waiting for the GPU vs. reading experts.

The preset numbers come from n3komata's measurements on the BC-250 (fixed K 3
≈ 11 tok/s, 3..6 @ 0.60 ≈ 8 tok/s, 4..8 @ 0.80 ≈ 5 tok/s on IQ3_XXS) and are
meant to be re-measured with this build.

## Source

`flashnext-b13019.patch` applies to llama.cpp b13019 (7f6ead1):

    git checkout 7f6ead1 && git apply flashnext-b13019.patch
