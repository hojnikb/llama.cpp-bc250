---
layout: default
title: llama.cpp-bc250
---

*Running a 70 GiB model on a 16 GB crypto-mining board, because nobody said we couldn't.*

[Source on GitHub](https://github.com/hojnikb/llama.cpp-bc250) · [Technical notes](technical.md) · [Changelog](https://github.com/hojnikb/llama.cpp-bc250/blob/main/CHANGELOG.md) · [Download](https://github.com/hojnikb/llama.cpp-bc250/releases/latest) · [Issues](https://github.com/hojnikb/llama.cpp-bc250/issues)

The **AMD BC-250** is a mining board built around a cut-down PlayStation 5 APU: an RDNA1
GPU (gfx1013), a 6-core Zen 2, and 16 GB of memory that CPU and GPU share, often not very
politely. It was designed to mine cryptocurrency, retired from that line of work, and can
now be bought for less than a nice dinner. These are patches for
[llama.cpp](https://github.com/ggml-org/llama.cpp) that put it to work on large language
models instead.

The headline act is **Qwen3.8 Flash-Next**: 125 billion parameters, 512 experts per
layer, and a 70 GiB GGUF at IQ3_XXS. That is about four and a half times the board's
memory, which would normally end the conversation. Here, the routed experts stay on the
NVMe drive and get called up through a GPU expert cache when a token needs them, the way
a small restaurant keeps the popular dishes warm and the rest in the freezer.
Everything else runs on the GPU. Other MoE models of the Qwen 3.5–4 family work the same
way, and so does **NemoChonk-Nano-95B-A7B** (Mistral 5 Nano), now the main target for speed work.
[Which models](#which-models) lists what runs and how.

The build drops straight into **Unsloth Studio** as its custom llama.cpp folder. For any
model that actually fits, it is plain upstream llama.cpp and minds its own business.

> **Test status (rev 42).** Rev 42 moves the patches to llama.cpp b13666 and tidies them up; it adds no features. A
> board run on 2026-12-23 gave the same speeds as rev 41.5 or slightly better (balanced 30.3 against 28.7 tok/s, which is within
> the usual spread), with nothing killed. The KLDs were not measured again on the board; in the sandbox they are unchanged. The
> tables below are from revisions 41.2 to 41.5.
>
> **Board results.** With **Omko's IQ3_XXS quant** NemoChonk runs at **28–29 tok/s** balanced and **18–21 tok/s**
> quality, and about 25 with quality's faster setting. The board run of rev 41.4 (2026-12-23) showed that the warm start
> while idle works: 13.4 s instead of 18.9 s for the first prompt and reply after a start. It is the default from
> rev 41.5 on. Drafting with NemoChonk's MTP head works too, but it is slower than not drafting, so it stays off. A
> board run of rev 41.5 the same day confirmed both: the default warm start (13.4 instead of 18.5 s) and drafting without running
> out of memory. See [the results](#nemochonk-nano-95b-a7b).
>
> **Don't use rev 41 with `--moe-layer-major 1`:** it runs the board out of memory. Rev 41.1 fixed that.
>
> **Unsloth Studio users:** a Studio log from 2026-12-21 still showed build 13451 (rev 37). Copy the new folder over
> Studio's custom llama.cpp folder to get rev 38–42.

## Which models

The build is llama.cpp **b13666**, so it loads everything mainline loads. What the patches do depends on whether the
model fits in the board's memory:

| model | mode | status |
|---|---|---|
| **NemoChonk-Nano-95B-A7B-Preview** (`nemochonk`, 512 experts, MXFP4) | NVMe | Supported since rev 37 and the main focus since rev 38.1. **Recommended: [Omko's IQ3_XXS](https://huggingface.co/omko-ai/NemoChonk-Nano-95B-A7B-Preview-llama_cpp-GGUF)** (41.4 GB): 28–29 tok/s balanced, 18–25 quality, long prompts 196 tok/s. unsloth's UD-Q4_K_XL (53.4 GB): 18.5–21.6 balanced, 13.8–16.1 quality, long prompts 163–213. AtomicChat's MXFP4_MOE works too. All with a copy on a USB drive. [Details](#nemochonk-nano-mistral-5-nano) |
| **Qwen3.8 Flash-Next** (`qwen4exp`, 125B, 512 experts) | NVMe | The headline model; the presets were tuned on it. Board: ~16 tok/s balanced with the USB copy, 10.3 quality (rev 37) |
| Other Qwen 3.5 / 3.6 / 4 MoE models (`qwen35moe`, `qwen4exp`) | NVMe when the experts don't fit | Work the same way; layer-major prompts too. Tested in the sandbox, not on the board |
| **Inkling-2-Mini** (`inkling2`) | regular | Fused Vulkan ops: 57.8 tok/s at 32k through the server (rev 37) |
| **Muse-Glimmer-1.5-30B** (`muse-glimmer`, dense) | regular | Plain mainline (11.8 GiB at IQ3_XXS). Since b13539: images *and video* through its mmproj (`--mmproj`, projector type `muse-glimmer-1.5`, upstream #35153). Not measured with this build |
| Qwen3.8-27B and other dense models that fit | regular | Plain mainline; the patches leave them alone |

NVMe mode switches on by itself (`--nvme-mode auto`) for any MoE model whose routed experts don't fit in memory, as
long as its experts are stored in the usual per-layer expert tensors. Layer-major prompts (`--moe-layer-major`) are
implemented for `qwen4exp`, `qwen35`, `qwen35moe` and `nemochonk`.

Since b13539 for NemoChonk:
- **Recurrent rollback** (#35206), which speculative decoding needs for its linear-attention layers.
- **Built-in MTP drafting** (#35052). Omko's files come with the MTP head; the launcher leaves it out (one line in the log)
  unless you ask for drafts: `--nvme-spec --spec-type draft-mtp --spec-draft-n-max 1`. **Leave it off:** on the board one
  draft makes balanced slower (21–22 instead of 28–29 tok/s), and with drafts quality runs at about half its speed
  ([numbers](#drafting-with-the-mtp-head)).

## Results on the board

### NemoChonk-Nano-95B-A7B

**What you get now** (board runs of 2026-12-22 and 23, rev 41.2 to 41.4; one BC-250 with 16 GB, a second copy of each model
on a USB drive). KLD and top-1 are against UD-Q4_K_XL with the router's own experts, on the same 2 × 512 tokens; lower KLD is
closer:

| quant | options | KLD | same top token | short chats | after a ~9,500-token prompt |
|---|---|---|---|---|---|
| **Omko IQ3_XXS** (41.4 GB) | `--moe-preset balanced` (default) | 0.183 | 81% | **28–29 tok/s** | |
| **Omko IQ3_XXS** | `--moe-preset quality --moe-route-bias 1` | 0.097 | 86% | **25** | 23 |
| **Omko IQ3_XXS** | `--moe-preset quality` | **0.064** | **88%** | **18–21** | |
| **Omko IQ3_XXS** | `--moe-preset quality --moe-dynamic-k 4:8:0.9` | **0.051** | 89% | **16** | |
| UD-Q4_K_XL (53.4 GB) | `--moe-preset balanced` | 0.182 | 81% | 18.5 | |
| UD-Q4_K_XL | `--moe-preset quality` | 0.077 | 86% | 13.8 | 11.7 |

- The KLDs carry an error of ±0.003 to ±0.013, top-1 of about ±1.6 points. IQ3_XXS alone (exact routing) is at 0.032.
- The first and third row are from rev 41.4, whose KLD runs use the whole expert cache, as a server does. The other rows
  had less cache, which makes them look slightly worse than they are (balanced was 0.204–0.207 that way).
- Omko's IQ3_XXS with `quality` is faster than Q4 with `quality` and no further from the full model. Its `balanced` is
  within the error of Q4's.
- Speeds are the mean of three 128-token replies (64 tokens after the long prompt), and two equal rows of one run were 12%
  apart. A server's first reply is slower while the cache fills, see the warm start below.
- In a coding agent (opencode, `quality`, 128k context) replies of 8,000 tokens ran at 17 tok/s, and a 9,200-token prompt
  went in at 153–171 tok/s.

**The first reply after a start** (balanced, everyday requests, rev 41.4):

| | first prompt | first reply | prompt + reply |
|---|---|---|---|
| without the warm start | 8.6 s | 12.4 tok/s | 18.9 s |
| **`--moe-warm idle`** (default since rev 41.5), 10 s after the start | **6.1 s** | **17.5** | **13.4 s** |
| the same, request right after the start | 8.0 s | 13.3 | 17.6 s |

It needs a list from an earlier session, so the very first start is always cold.

#### Drafting with the MTP head

| | tok/s, rev 41.4 | rev 41.5 | drafts accepted | tokens a step |
|---|---|---|---|---|
| balanced | 28.4 / 28.0 | 28.7 | | 1 |
| balanced, 1 draft | 22.4 | 20.5 | 65–68% | 1.6–1.7 |
| balanced, 2 drafts | out of memory | 18.0 | 58% | 2.1 |
| quality | 20.7 | | | 1 |
| quality, 1 draft | out of memory | 11.0 | 71% | 1.7 |
| quality, 2 drafts | 10.0 | 9.4 | 53–58% | 2.0–2.1 |

A step that checks drafts takes about as much more time as the accepted tokens save, and it needs more different experts from
the disk: 25 instead of 12 ms of reading for each token kept (balanced, 1 draft). Rev 41.5 counts
the memory drafting needs, so it no longer runs out (at least 1142 MiB stayed available); that leaves less for the expert cache.

Prompts (layer-major, the default):

| prompt | context | quant | speed | time |
|---|---|---|---|---|
| ~9,500 tokens | 64k | Omko IQ3_XXS | **196 tok/s** | 48 s |
| ~9,500 tokens | 64k | UD-Q4_K_XL | 163 | 58 s |
| ~16,300 tokens | 128k | UD-Q4_K_XL | 211 | 77 s |
| ~16,300 tokens | 256k, q4_0 K/V | UD-Q4_K_XL | 210 | 78 s |
| ~330 tokens | 64k | Omko IQ3_XXS / UD-Q4_K_XL | 26–36 / 17–24 | 9–20 s |

After the 16,300-token prompts balanced decoded at 16.0 tok/s at 128k and 12.5 at 256k (9.9 and 15.1 in the two replies).
A second turn of a chat processes only the new tokens and ~84 old ones: first token after about 5.5 s (rev 41.1).

**How it got here** (UD-Q4_K_XL from rev 39 on, with the USB copy):

| rev | what made it faster | balanced | quality | ~9,500-token prompt |
|---|---|---|---|---|
| 37 | first NVMe support (AtomicChat's MXFP4) | 11.3 tok/s | 6.8 | 54 tok/s |
| 38.1 | read-ahead of predicted experts, command buffer reuse | 11.9 | 6.9 | |
| 39 | read-ahead in every preset, the USB copy | 14.1 | 8.8 | 67 |
| 40.3 | prompt room: the cache uses the prompt's buffers while decoding; 4096-token prompt batches | 20.9 | 12.3 | 96 |
| 41 | prompt room by default | 21.6 | 16.1 | 93 |
| 41.1 | layer-major prompts (the default since 41.2) | | | 167 |
| 41.2 | the cache may use all free memory | 18.5 | 13.8 | 163 |
| **41.2** | **the same with Omko's IQ3_XXS** | **29.3** | **24.9** | **196** |

Q4's 18.5 and 13.8 in rev 41.2 against 21.6 and 16.1 in rev 41 look like the spread between runs, not the code: the first
reply missed the same experts in both runs while the disk took 142 instead of 86 ms a token, and quality on the fixed text
takes 132 ms a token as in rev 40. Compare within one run: the prompt room gave +45% (balanced, rev 41), layer-major
prompts +77% (64k, rev 41.1), Omko's quant +58% (balanced) and +80% (quality, bias 1).

At 128k the reply after a layer-major prompt is slower than after a prompt in the default order (16 against 19–21
tok/s): the prompt takes 2.6 GiB back from the cache instead of 1.8, and those experts have to be read again. The prompt
itself is about two minutes faster. More in [NemoChonk-Nano](#nemochonk-nano-mistral-5-nano).

### Qwen3.8 Flash-Next

Qwen3.8 Flash-Next IQ3_XXS on one BC-250 (Vulkan, RADV Mesa 26.3, NVMe). Decode speed in
tokens per second for three 128-token chat replies, with the GPU governor in charge:

| preset | tok/s | KL divergence to all experts |
|---|---|---|
| `balanced` (default) | 15.5 / 14.6 | 0.33 |
| `quality` | 13.5 / 11.8 | 0.19 |
| `quality-exact` (4–8 experts, no substitutions) | 4.5 / 5.1 | 0.10 |
| `fast` (3 experts per token) | 7.0 / 11.3 / 9.9 | 0.47 |

Rev 30's `balanced` and `quality` substitute cached experts for uncached ones
(`--moe-route-bias 1`). On the board, balanced without substitutions ran at 9.6 / 7.9
tok/s with the same KL (0.327), so substitution costs nothing measurable there.
`--moe-route-bias 0.5` is the more faithful middle: KL 0.29, about 11 tok/s.
`quality-exact` is the old `quality` for when every expert should be the router's own pick.

Prompts go in at 15–24 tok/s for short chats, about 60 tok/s for long ones, and 80–90
tok/s with layer-major prompts. Before
these patches, upstream's own expert uploads managed 1.5–2.4 tok/s on the same board, a
pace best described as "contemplative". The `balanced`, `quality` and `quality-exact` rows are rev 35 (2026-12-16, llama.cpp b13358),
under the governor with `--gpu-boost` and the CPU boost. Rev 34's on b13235 were 16.2 / 18.6,
11.1 / 11.7 and 4.4 / 4.9: the two runs are within the board's run-to-run spread. Long Studio
chats are slower (Studio quality with the vision projector: 10.5 tok/s on rev 36, 15.1 without it). The `fast` row was measured with the clock
pinned at 2000 MHz (rev 23).

Rev 32 on the board:
- Quality's prompt batch went from 1024 to 2048, so a ~4800-token prompt now goes in at
  57 tok/s instead of 39.
- **The CPU governor `performance`** made decoding 10–14% faster. Rev 34 gets the same effect
  without root: a utilization clamp asks schedutil for full speed while llama.cpp's own
  threads run (`--moe-cpu-boost`, on by default); see rev 34 below.
  Measured with the governor: `balanced` went from 73 to 63 ms per token, `quality` from 102 to 92. Most of
  the gain is time between layers. Without the clamp (an older kernel), set the governor
  yourself: `sudo cpupower frequency-set -g performance`.
- Capping substitution routing at 10% of the router weight (`--moe-route-cap 0.1`) gives a
  KL divergence of 0.108–0.110 at 194–201 ms per token. That is nearly `quality-exact`'s
  0.102 and about 15% faster, but half `quality`'s speed.
- A copy of the model on a USB drive took `quality-exact` from 234 to 206 ms per token, and
  its prompts from 12.7 to 18.5 tok/s (rev 32.1 run).

Rev 34 on the board (2026-12-15). The ms per token come from the server's own decode
breakdown and include the first, cold reply:

| row | tok/s (first / 2nd / 3rd reply) | ms per token | of which between layers | expert I/O | cache hits |
|---|---|---|---|---|---|
| balanced (CPU boost on) | 8.5 / 16.2 / 18.6 | 80.9 | 37.1 | 37.0 | 93.6% |
| balanced, CPU boost off | 8.3 / 15.6 / 12.7 | 91.0 | 43.0 | 39.4 | 93.0% |
| balanced, rev 32 readbacks, boost off | 7.8 / 14.6 / 14.1 | 92.1 | 43.6 | 38.8 | 93.5% |
| balanced + GPU replay | 8.9 / 18.3 / 18.2 | 77.3 | 29.9 | 39.6 | 93.7% |
| balanced + warm start | **14.0** / 14.6 / 16.8 | 72.0 | 36.2 | 29.2 | 95.7% |
| quality | 7.5 / 11.1 / 11.7 | 112.7 | 39.1 | 66.8 | 91.6% |
| quality, CPU boost off | 7.0 / 9.7 / 12.5 | 118.0 | 46.3 | 62.6 | 91.9% |
| quality-exact | 4.1 / 4.4 / 4.9 | 236.0 | 46.6 | 181.5 | 76.9% |

- **The CPU boost works:** balanced 91.0 → 80.9 ms per token (−11%), quality 118.0 →
  112.7 (−4.5%). The time between layers fell by 14–16%, about as much as the
  `performance` governor gave.
- **One GPU wait per MoE layer:** 92.1 → 91.0 ms (−1%), with the wait for the GPU 5.3 →
  3.9 ms. Small, but it stays.
- **The GPU replay** gained 4.5% on top (80.9 → 77.3 ms; 93.7% of graphs replayed). In
  rev 32.1 it gained about 3%. It stays opt-in for now.
- **Warm start:** the first reply after a load went from 8.5 to 14.0 tok/s, and its prompt
  from 15.0 to 19.1 tok/s. All 3,988 experts in the list (6.6 GiB) were loaded in 15.5 s,
  so the server took 25 s to load instead of 9.
- **Layer-major prompts** on a ~9,500-token prompt (quality):

  | | prompt tok/s (1st / 2nd / 3rd) |
  |---|---|
  | token-major | 55.0 / 61.0 / 61.0 |
  | `--moe-layer-major 1` | 77.7 / 82.1 / 91.0 |

  - About 7,400 tokens of each prompt ran layer-major, in 64–76 s, with 59% of the expert
    copies skipped because the expert was already there.
  - Two of the three replies were identical to token-major. The third diverged a few words
    in. The expert cache was 330 MiB smaller (the reserve for the carried activations), and
    substitution routing depends on what is cached.
  - The lowest free memory seen was 713 MiB instead of 944.
  - With 2-layer windows, the server ran out of memory and the watchdog stopped it. That row
    is now opt-in (`FN_LM2=1`).
- No MTP head was installed, so the MTP rows did not run.
- **The second run** agreed:
  - CPU boost: balanced 70.7 → 62.5 ms per token and quality 92.0 → 82.5 (TSV, replies 2 and 3);
  - replay −5%;
  - warm start: first reply 8.7 → 13.0 tok/s, with its 6.0 GiB loaded in 7.9 s (762 MiB/s);
  - layer-major: prompts 52 / 57 / 61 → 84 / 91 / 91 tok/s, with all three replies identical to token-major.
- **The MTP head** (`ewhacc/qwen38-mtp-outq4_K-expsq4_K`) took 2.6 GiB:
  - 1.9 GiB of weights;
  - 0.57 GiB of GPU compute buffer and 0.13 GiB of host compute buffer.
  
  Rev 34 took only 2.2 GiB of that out of the expert cache, leaving the cache at 4.3 GiB. The
  watchdog stopped all three MTP rows at 560–670 MiB free. Until rev 35 counts the buffers, the
  test keeps 768 MiB more free for those rows (`FN_MTP_RESERVE_MIB`).

The KL divergence column is how far each preset's answers drift from the full model's.
Lower is closer. `fast` is the friend who skims the book; `quality` read it twice.

### The smaller models

Two models that fit in memory, compared with mainline llama.cpp b13019 on the same board
(GSQ-RCO-IQ3_S quants, Vulkan, `llama-bench` decode `tg128` and prompt `pp512`):

| model | mainline b13019 | llama.cpp-bc250 | difference |
|---|---|---|---|
| Inkling-2-Mini, decode | 44.3 tok/s | 61.2 tok/s | **+38%** |
| Inkling-2-Mini, prompt | 392 tok/s | 430 tok/s | +10% |
| Qwen3.8-27B, decode | ~23 tok/s | 22.8–23.2 tok/s | none |
| Qwen3.8-27B, prompt | ~175 tok/s | 168–180 tok/s | none |

Through the server, as Studio runs it (rev 35, 128-token replies): Inkling-2-Mini decodes at
57 tok/s at 32k and at 64k context (q8_0 KV), with ~270 tok/s on short prompts.

**Inkling-2-Mini** gains come from fusing its many small ops into a few larger Vulkan ops:
- the SITU GLU;
- the short convolution;
- the l2-norm clip;
- above all, the depth mix (+8% by itself).

On this GPU every dependent dispatch costs a few microseconds of barrier. Stock llama.cpp
issued close to 4,000 dispatches per token; the fused graph issues 2,082. It also holds
up with a long context: 56.5 tok/s at a depth of 4096.

**Qwen3.8-27B** is a plain dense model, and the patches leave it alone. A sweep of the
mat-vec kernel settings found nothing better than the defaults: it already reads its
weights at about 250 GB/s, and moving 10.9 GB per token at that rate is a physics problem
rather than a software one. It is in the table so nobody has to wonder.

All the figures in this section come from revisions built on b13019. The 27B and Inkling
don't care about the GPU governor: they keep the GPU busy enough on their own.

### NemoChonk-Nano (Mistral 5 Nano)

**NemoChonk-Nano-95B-A7B-Preview** (95B total, 7B active, 512 experts, top-10, MXFP4 experts) is supported by mainline
llama.cpp since b13445 (this build: b13666). Rev 37 adds NVMe mode for it: 44.6 GiB of experts stream from the disk, 4.3 GiB go on the GPU.
Recommended for the board: [Omko's IQ3_XXS](https://huggingface.co/omko-ai/NemoChonk-Nano-95B-A7B-Preview-llama_cpp-GGUF)
(one file, 41.4 GB; 33.1 GiB of experts), the fastest one measured:

```sh
hf download omko-ai/NemoChonk-Nano-95B-A7B-Preview-llama_cpp-GGUF \
    NemoChonk-Nano-95B-A7B-Preview-llama_cpp-OM-IQ3_XXS-41.4GB.gguf --local-dir ~/models/omko
./llama-server -m ~/models/omko/NemoChonk-Nano-95B-A7B-Preview-llama_cpp-OM-IQ3_XXS-41.4GB.gguf --moe-preset quality
```

- `--moe-preset balanced` is the default and the fastest (29.3 tok/s). `quality` stays closest to the full model (20.0),
  and `--moe-preset quality --moe-route-bias 1` is in between (24.9).
- For a second copy of the file on a USB drive, put it under `<usb drive>/models/`; it is found by itself.
- unsloth's UD-Q4_K_XL and AtomicChat's MXFP4_MOE (two shards each, 53.4 GB, open the first shard) work the same way. They
  keep the native 4-bit experts and are slower.
- The presets work as for Flash-Next. The read-ahead is adapted: NemoChonk picks its experts from a separate input
  (the block's shortcut), so the next layer's router reads that input. `FLASHNEXT_NC_EXACT=1` turns off everything
  that changes the routing.
- On the board (rev 37, AtomicChat's MXFP4_MOE, 128-token replies; later revisions are in the results table):

  | preset | tok/s | KL against the router's own experts |
  |---|---|---|
  | `balanced` | 11.3 (13.0 with the USB copy) | 0.199 |
  | `fast` | 9.4 | – |
  | `quality` | 6.8 | 0.082 |
  | `quality-exact` | 3.7 | 0.035 |
  | `FLASHNEXT_NC_EXACT=1` | 2.35 | 0 |

  Rev 37 left 1.6–2.3 GiB unused; rev 38 gave most of it to the expert cache.

- Later speeds are in the [results table](#nemochonk-nano-95b-a7b). The quality cost of the presets, as KL
  against the router's own experts (rev 39/40, UD-Q4_K_XL): quality-exact 0.035, quality 0.074, balanced 0.193–0.201,
  fast 0.384. Speed in the server rows: quality-exact 206 ms a token (rev 39), fast 47 (rev 40.1).
- A second turn of a chat is cheap: after a 9,500-token prompt the next turn processed 84 tokens again, and its first
  token came after 5.7 s (rev 40.3).
- Sparse attention (each token attends to the 2048 earlier tokens its indexer picks) is mainline's.
- `--moe-mirror auto` works with two shards as well: both go under `<usb drive>/models/`.
- AtomicChat's GGUF carries a text-only chat template. `--chat-template-file nemochonk.jinja` (in the built folder)
  adds tools and thinking.
- The [nemochonk fork](https://github.com/hojnikb/llama.cpp-bc250-nemochonk) was its testing ground; it is no longer
  needed.

## Quick start

### Download

The [latest release](https://github.com/hojnikb/llama.cpp-bc250/releases/latest) has a ready-made build. Download its
`.tar.gz`, then:

```sh
tar xzf llama.cpp-bc250-rev42.tar.gz
cd llama.cpp-bc250
./llama-server --version        # rev 42: build 13672
```

It needs 64-bit Linux with glibc 2.38 or newer and libstdc++ from GCC 13.2 or newer (Arch / CachyOS, Ubuntu 24.04, Fedora 39,
Debian 13, or later), a Vulkan driver (Mesa's RADV on the BC-250) and the Vulkan loader. Unpack a new release into a folder of
its own, so you can go back to the old one.

### Build it yourself

```sh
git clone https://github.com/hojnikb/llama.cpp-bc250
cd llama.cpp-bc250
./build.sh                      # clones llama.cpp b13666, applies the patches, builds
```

Now make a coffee: since b13358 llama.cpp builds its own Shaderc (with glslang and SPIRV-Tools,
downloaded from GitHub during the build), which takes a while. The Vulkan shaders are now
compiled when they are first used, so the first reply after each start takes a few seconds
longer. The result lands in
`dist/llama.cpp-bc250`, holding the llama.cpp binaries and libraries plus the benchmark
scripts. `./build.sh --ref latest` tries the newest llama.cpp release instead; if the
patches no longer apply there, the script says so and points you back to the tested one.
`./build.sh --help` lists the rest.

What the build needs:

| distribution | packages |
|---|---|
| Arch / CachyOS | `git cmake base-devel vulkan-headers vulkan-icd-loader` |
| Debian / Ubuntu 24.04+ | `git cmake build-essential libvulkan-dev` |
| Fedora | `git cmake gcc-c++ vulkan-headers vulkan-loader-devel` |

Plus network access during the build (for Shaderc). Without it, pass a Shaderc checkout:
`./build.sh --cmake "-DGGML_VULKAN_SHADERC_SOURCE_DIR=/path/to/shaderc"`.

### Unsloth Studio

Point Studio → Settings → llama.cpp → custom folder at the unpacked `llama.cpp-bc250`
folder (`dist/llama.cpp-bc250` if you built it), or set
`UNSLOTH_LLAMA_CPP_PATH`. Load the model as usual. A MoE model that does not fit notices
by itself, switches to NVMe mode and picks the `balanced` preset. No paperwork. A model
that fits, such as Inkling-2-Mini, stays in regular mode at full speed. If its weights fit
but the context you set doesn't, it gets a q8_0 KV cache, or the largest context that fits;
the log says which.

To pick another preset, add it to the model's extra llama-server arguments, with the flag
and the value as separate entries: `--moe-preset` `fast`. Or set it once for every model
as an environment variable: `LLAMA_ARG_MOE_PRESET=quality`.

Two things Studio does by itself cost Flash-Next speed, and rev 36 handles both:
- **Context checkpoints.** Studio asks for 9 of them, at 113 MiB each. On this board they come
  out of the expert cache, so the launcher lowers them to 2
  (`FLASHNEXT_CTX_CHECKPOINTS=N` keeps N).
- **The vision projector.** For Flash-Next Studio loads it, and it takes about 1.1 GiB. It is
  now counted from the start, so the cache no longer shrinks after the first requests. If you
  don't send images, `--moe-vision` `off` leaves it out and gives that memory to the expert
  cache instead. On the board (rev 36, quality, ~9,500-token prompt) that was 15.1 tok/s
  instead of 10.5.

### Without Studio

```sh
cd llama.cpp-bc250               # the unpacked folder, or dist/llama.cpp-bc250 if you built it
./llama-server -m ~/models/Qwen3.8-Flash-Next-IQ3_XXS-00001-of-00002.gguf --moe-preset balanced
```

## What the patches add

- **NVMe mode** (`--nvme-mode auto|on|off`). It switches on by itself for a MoE model
  whose experts do not fit:
  - every layer runs on the GPU;
  - the routed experts are read from the GGUF with `O_DIRECT` into a GPU expert cache;
  - the cache is sized from the memory that is actually free.
- **Presets** `fast`, `balanced`, `quality` and `quality-exact` (`--moe-preset`), for
  choosing how many corners get cut. All of them keep the KV cache in q8_0 (`-ctk`/`-ctv`
  to override), which leaves ~300 MiB more for experts at no measurable cost:
  - **Dynamic K:** a token stops recruiting experts once their router weight reaches a
    share of the model's top-K weight.
  - **Cache-aware routing:** the 4th and later experts are skipped if they aren't already
    in the cache. If they weren't home, they don't get a call.
  - **Substitution routing** (balanced and quality, rev 30): an expert that is still on
    the disk may be replaced by a cached runner-up with at least 37% of its router
    weight. The understudy goes on with its own weight.
  - **Caps:** each preset sets a context cap and a thinking cap, so the model doesn't
    deliberate for 4,000 tokens over "hi". The context caps are 32k for `fast` and
    `balanced` and 64k for `quality`. Since rev 35, a context above 64k set with `-c` (Studio's
    Context Length) is honored. The expert cache gives up the memory for it, so decoding is
    slower, and it stops at 3 GiB (`FLASHNEXT_MIN_CACHE_MIB`). Studio's Auto context (64k)
    keeps the preset's cap. `--nvme-ctx-cap N` sets the cap yourself (0 = none).
  - **Prompt batch:** 2048 tokens. Since rev 32 that includes quality and quality-exact,
    because the q8_0 KV cache left room for it at 64k context. With an F16 KV cache above
    32k they drop back to 1024.
- **I/O engine:**
  - staged uploads through pinned memory;
  - read-ahead of the next layer's predicted experts, guessed with the next layer's router. Since rev 38.1 four threads share each read in 256 KiB chunks and the
    USB copy is read too (`FLASHNEXT_PREFETCH_THREADS=2 FLASHNEXT_PREFETCH_MIRROR=0` is the rev 38 way);
  - the next GPU submission is recorded while the expert reads are still running.
- **Elastic expert cache.** When the rest of the system needs memory, the cache gives
  some back, and it takes it again later. It uses Vulkan sparse buffers, so the GPU and
  Linux can share the 16 GB without either of them calling the out-of-memory killer.
- **Prompt room (rev 40, default for NemoChonk since rev 41).** Prompts need larger compute buffers than decoding
  (2.8 GiB at 32k with 4096-token batches). They are freed after each prompt, the elastic cache grows into that memory
  while decoding, and gives back what the compute buffers need when they grow again (plus a margin), keeping its most
  valuable experts. With it NemoChonk also gets a 64k context cap and layer-major prompts. Board: 16–31% less time
  a token (up to 45% more tok/s). `--moe-prompt-room off` turns it off, `on` turns it on for other models (not measured there).
- **GPU clock boost.** Flash-Next keeps the GPU busy only about 13% of each token, in short
  bursts between disk reads. [cyan-skillfish-governor](https://github.com/filippor/cyan-skillfish-governor)
  reasonably concludes nothing is happening and naps at about 600 MHz, which makes
  decoding roughly 25% slower.
  - While the model computes, the build asks the governor over D-Bus for its performance
    mode, and hands the clock back between requests.
  - The governor needs `dbus.enabled = true`. Without the governor the boost stays off.
- **A second drive (experimental, rev 28).** The M.2 slot is PCIe 2.0 x2, about 1 GB/s at
  best, and Flash-Next keeps it busy. `--moe-mirror DIR` points at copies of the model files
  on another drive, for example an NVMe SSD in a USB 3 enclosure. Extra I/O threads then
  read experts from both drives at once, so the model is fetched from two freezers instead of
  one.
  - Since rev 29.2 you don't even have to point at it: put the GGUFs in a `models` folder
    on the USB drive and `--moe-mirror auto` (the default) finds them. `--moe-mirror off`
    turns that off.
  - Each copy is checked against the original before it is used.
  - Whether it helps depends on whether the two drives really have separate paths.
    `scripts/fn-disk-test.py` measures that in a minute, and `fn-rev28-test.sh` measures
    the whole thing.
- **Substitution routing (experimental, rev 29).** When the router asks for an expert that
  is still on the disk, `--moe-route-bias B` checks whether a runner-up that is already in the
  GPU cache would do almost as well, and sends that one in instead. The understudy goes on
  with its own router weight, and a long trip to the freezer is skipped.
  - B = 1 accepts an understudy with at least 37% of the original's weight. Bigger B is
    faster and less faithful; the exit log says how much router weight was swapped.
  - Off by default, because it changes the output, and only the board can say whether the
    speed is worth it. `--moe-route-bias-mtp B` does it only for MTP drafts, which the
    model checks anyway, so the output stays exact.
- **Limits for substitution routing (experimental, rev 32).** `--moe-route-cap F` lets a
  token give away at most a share F of its kept router weight per layer (0.1 = 10%), and
  `--moe-route-protect N` never replaces the router's top N experts. On the board both the
  KL divergence and the time per token went almost linearly with the displaced weight:
  - cap 0.1: 4% displaced, KL 0.108, 194 ms;
  - protect 2: 16% displaced, KL 0.172, 110 ms;
  - quality: 19% displaced, KL 0.178, 96 ms.

  So there is no free middle; both stay off.
- **GPU replay (experiment, rev 32, fixed in 32.1).** Every MoE layer of a decode step is
  its own GPU submission, and recording those commands again for every token costs CPU
  time between layers. `--moe-gpu-replay on` (or `GGML_VK_REPLAY=1`) records a layer's
  Vulkan command buffers once and submits them again for as long as the graph stays the
  same. Nothing is computed differently: the same commands, just not typed out again.
  - **Rev 32:** on the BC-250 every capture was given up, because on an integrated GPU some
    buffer clears are done by the CPU.
  - **Rev 32.1:** repeats those CPU-side clears and copies before each replayed submit.

  - **Rev 32.1 on the board:** 94–98% of the graphs replayed, with identical output. The
    CPU time between layers dropped 8–17 ms per token, but the time waiting for the disk
    grew by nearly as much, because the reads had been running under that recording time.
    Net gain: about 3% for balanced and nothing for the disk-bound presets. It stays off.
  - **Rev 38.1:** upstream now does the same thing (#34011, command buffer reuse, on by default), so ours is gone.
    `--moe-gpu-replay off` turns upstream's off (`GGML_VK_DISABLE_GRAPH_REPLAY=1`); the exit log says how many splits
    were replayed ("flashnext GPU replay: …", 92% in the sandbox, also with the integrated-GPU paths forced).
- **One GPU wait per MoE layer (rev 33/34, default).** Each MoE layer reads back the
  selected experts, the read-ahead prediction and the routing candidates. On Vulkan each
  of those reads was a GPU round trip of its own; now they go through pinned memory and
  share one. `FLASHNEXT_AUX=0` restores the old behaviour.
- **CPU boost (rev 34, default).** A utilization clamp (`uclamp.min`) on llama.cpp's own
  threads makes schedutil clock the CPU up when they run, without root. On the board the
  `performance` governor gave 10–14%, and the clamp gave 5–11% (rev 34 board run).
  `--moe-cpu-boost off` turns the clamp off.
- **Warm start (rev 34).** The list of cached experts is saved to
  `~/.cache/llama.cpp-bc250/<model>.hot` now and then and at exit. With `--moe-warm on` it is
  read back into the cache at start, so the first reply after a load doesn't start cold.
  Without it, the first reply on the board ran at about half speed. With it, the first
  reply went from 8.5 to 14.0 tok/s, at the cost of 15 s more load time. The idea comes
  from tandem.cpp.
  - **`--moe-warm idle` (rev 41.4, the default since rev 41.5)** answers right away and loads the list while there is no
    request, in steps of about 0.1 s. A request that comes in goes first; free slots are filled in the next pause. NemoChonk
    on the board: 7.7 GiB in 8 s, first reply 12.4 → 17.5 tok/s. Not measured with Flash-Next yet.
  - `--moe-warm on` loads before the server answers. With NemoChonk that saved nothing, counted from the launch (rev 41.3).
    `save` only writes the list, `off` does neither.
- **Layer-major prompts (rev 34, default for NemoChonk since rev 41.2).** `--moe-layer-major 1` runs every batch of a long
  prompt through one layer before moving to the next, so each layer's experts are read once per prompt instead of once
  per batch. Long prompts are disk-bound: a 9,500-token prompt read all of NemoChonk's 44.6 GiB of experts three times.
  Ported from tandem.cpp (MIT). In the sandbox the output matched the normal path; the largest per-token KL divergence
  was 9·10⁻⁶.
  - NemoChonk: up to 16384 tokens at a time; 1.8–2.7 times as fast on the board. The server reports progress, and stops a
    cancelled request, only after such a pass (up to ~80 s). `--moe-layer-major 0` turns it off.
  - Flash-Next (`--moe-layer-major 1`): up to 8192 tokens at a time; the last 2052 tokens of a prompt go in on their own.
    A 9,500-token prompt went in 35–49% faster on the board (61 → 82–91 tok/s, rev 34). Use 1-layer windows: 2 ran out of
    memory.
- **MTP drafting with a separate MTP head (rev 34, experiment).** `--moe-mtp auto` finds
  an MTP-only GGUF and drafts with it. For Qwen3.8 that is `ewhacc/qwen38-mtp-outq4_K-expsq4_K`
  (2.5 GiB; `hf download ewhacc/qwen38-mtp-outq4_K-expsq4_K`). The head stays on the GPU,
  and its memory comes out of the expert cache. On the board (rev 35) it does not pay off:
  - balanced: 60% of the drafts accepted, but 103 ms per token instead of 66;
  - quality-exact: 90% accepted, but 360 ms instead of 210.

  The 2.1 GiB it takes from the expert cache costs more than the drafts save. Leave it off.
- **MTP drafting in NVMe mode** (`--nvme-spec --spec-type draft-mtp`), for GGUFs that come
  with an MTP head, such as Qwen4-35B-A3B or Omko's NemoChonk files. Since rev 41.4, substitution routing and
  read-ahead also cover the small batches that check the drafts (`--moe-spec-tokens`, by default the draft length + 1).
  Slower than not drafting on the board ([numbers](#drafting-with-the-mtp-head)), so it is off unless you ask for it.
- **Inkling-2 fused ops:** depth-mix scores and apply, the SITU GLU, the short
  convolution and the l2-norm clip, each as a single Vulkan op.

Every option, its default and the measurements behind it are in
[docs/technical.md](technical.md). The full saga is in [CHANGELOG.md](https://github.com/hojnikb/llama.cpp-bc250/blob/main/CHANGELOG.md).

## Applying the patches yourself

```sh
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout b13666                         # the release in patches/BASE
git am /path/to/llama.cpp-bc250/patches/*.patch
cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
```

The six patches (rev 42 sorted the eighteen of rev 41.5 by subject; what each revision did is in the
[changelog](https://github.com/hojnikb/llama.cpp-bc250/blob/main/CHANGELOG.md)):
1. **llama: revert** upstream's prefill-scratch MoE cache (#33473), which this project's expert cache replaces.
2. **ggml:** the Vulkan backend and the scheduler: buffers that can grow and shrink, compute buffers that can be freed,
   fused ops for Flash-Next and Inkling-2.
3. **llama: top-p** without sorting the whole vocabulary. Works without the other patches.
4. **llama: the expert cache**, reading from the disk, routing, layer-major prompts, the warm start.
5. **models:** the graphs of NemoChonk, Qwen 3.5 MoE, Flash-Next and Inkling-2.
6. **common, server, tools:** the launcher, the presets and the options.

Upstream's `--moe-cache-fit` (b13435) is left in for regular mode; in NVMe mode the launcher sizes the cache and
the option is ignored (on the BC-250 it would not change anything: on an integrated GPU it counts all host experts
against the free memory).

Apply them together; they aren't designed to be served à la carte. They are made for
Vulkan. On CUDA they replace upstream's in-graph expert-cache lookup with this project's
cache, so CUDA users are better off staying on upstream.

## Measuring

`scripts/` holds the benchmarks behind every default. A setting becomes a default only
after the board has measured it as a win: no vibes. The scripts are copied into the
built folder.

- `fn-sacb-test.sh` compares two GGUFs as coding agents, about 5 hours a file: the 60 tasks of
  [SACB](https://huggingface.co/datasets/ilintar/SACB) through llama.cpp's own evaluator (`scripts/llama-eval`), where the
  model fixes small repositories with tool calls and hidden tests grade the result. It goes on after an interruption and
  needs bubblewrap, node and npm. Omko's IQ3_XXS solved 38 of 60 tasks, ISTA-DASLab's IQ3_S 37: no real difference.
- `fn-quant-test.sh` (fn-bench.sh quants) compares two quants of the same model, about 1 hour: speed in quality and
  balanced, a long prompt, 12 checked everyday requests, and KLD on documentation and on code. Omko's IQ3_XXS against
  ISTA-DASLab's IQ3_S: KLD 0.068 and 0.074 in quality, the same in balanced, so Omko's file stays the recommended one.
- `fn-rev41.5-test.sh` (fn-bench.sh rev415) tests NemoChonk-Nano with Omko's IQ3_XXS, about 15 minutes: the default warm start
  against a cold one, and whether drafting stays within the memory (`FN_PARTS="start mtp"`).
- `fn-rev41.4-test.sh` (fn-bench.sh rev414) tests NemoChonk-Nano with Omko's IQ3_XXS, about 45 minutes: MTP drafting with 1
  and 2 drafts, the warm start while idle, and the KLD of batches of 3 (`FN_PARTS="mtp warm kl"`).
- `fn-rev41.3-test.sh` (fn-bench.sh rev413) tests NemoChonk-Nano with Omko's IQ3_XXS, about 45 minutes: wider read-ahead
  and more experts in quality, bias 0.5 in balanced, and the warm start, with the KLD of each
  (`FN_PARTS="quality balanced warm kl"`).
- `fn-rev41.2-test.sh` (fn-bench.sh rev412) tests NemoChonk-Nano, about 1 hour: the new defaults at 32k to 256k, and
  Omko's IQ3_XXS and IQ1_M against UD-Q4_K_XL when they are downloaded (speed, KLD and top-1;
  `FN_PARTS="speed long omko kl"`).
- `fn-rev41.1-test.sh` (fn-bench.sh rev411) tests NemoChonk-Nano only, about 50 minutes: layer-major prompts at 32k, 64k
  and 128k, q4_0 K/V at 128k and 256k, the recall check, a second turn, and the read-ahead experiment last
  (`FN_PARTS="long kv chat ahead"`, `kl` adds the fixed text).
- `fn-rev41-test.sh` (fn-bench.sh rev41) tests NemoChonk-Nano only, about 2.5 hours, with the USB copy when there is
  one: the new defaults for balanced and quality; layer-major prompts with and without read-ahead at 32k, 64k and
  128k; q4_0 K/V at 128k and 256k, mainline's K/V file, and a recall check for the K/V types; a second turn with
  layer-major prompts (`FN_PARTS="speed long kv chat"`, `kl` adds the fixed text).
- `fn-rev40.3-test.sh` (fn-bench.sh rev403) tests NemoChonk-Nano only, about 2.5 hours, with the USB copy when there
  is one: balanced, quality and Studio's sampling with and without `--moe-prompt-room on`; 32k long prompts without
  the room, with it, with it and 2048-token batches, and with 256-token replies; 128k without and with the room and
  without the indexer chunks; second turns of a long chat (`FN_PARTS="speed long chat"`).
- `fn-rev40.2-test.sh` (fn-bench.sh rev402) tests NemoChonk-Nano only, about 1.5 hours, with the USB copy when there
  is one: balanced, quality and Studio's sampling with and without `--moe-prompt-room on`; 32k long prompts with 64-
  and 256-token replies with and without it, and a 4096-token prompt batch with it; 128k with and without it.
- `fn-rev40.1-test.sh` (fn-bench.sh rev401) tests NemoChonk-Nano only, about 1.5 hours, with the USB copy when there
  is one. `FN_PARTS="speed long kl"`: balanced, quality and Studio's sampling with and without `--moe-prompt-room on`,
  the new fast; ~9,500-token prompts at 32k and ~16,000-token prompts at 128k with and without the room; KL of fast and
  balanced. Every run logs what holds the memory at the start and the end; `FN_DROP_CACHES=1` drops the page cache
  first (root or passwordless sudo).
- `fn-rev40-test.sh` (fn-bench.sh rev40) tests NemoChonk-Nano only, about 2.5 hours, with the USB copy when there is
  one. `FN_PARTS="speed long kl"`:
  - `speed`: balanced, quality and balanced at 64k, each with and without `--moe-prompt-room on`; quality with
    read-ahead 1; fast with substitution routing; Studio's sampling on the CPU and on the GPU (`-bs`);
  - `long`: ~9,500-token prompts at 32k ± the room and layer-major with it; 128k with ~16,000-token prompts ± the room;
  - `kl`: fixed-text KL and speed of quality, quality-ra1, two "quality-lite" candidates, balanced, fast-route.
- `fn-rev39-test.sh` (fn-bench.sh rev39) tests NemoChonk-Nano only, about 2 hours. The rows read the USB copy when
  there is one (as Studio does); server rows get a warm-up and 3 timed requests. `FN_PARTS="speed kl"`:
  - `speed`: balanced (also `-nomirror` and `-pfold`, rev 38's read-ahead), quality (also `-ra0`, rev 38.1's),
    quality-exact, fast, Studio's sampling with the new and the old top-p, a long prompt;
  - `kl`: fixed-text runs (2 × 512 tokens, one at a time) for the KL divergence against the exact run and for the
    decode speed on the same tokens every time (exact, quality-exact, quality ± read-ahead, balanced, `-pfold`,
    `-nomirror`).
- `fn-rev38.1-test.sh` (fn-bench.sh rev381) puts NemoChonk first, about 2.5 hours. `FN_PARTS="nc fn ink kl"`:
  - `nc`: balanced and quality with the rev 38.1 changes and each against the rev 38 way (`-pfold`, `-noreuse`,
    `-studio-oldtopp`); read-ahead in quality (`-ra2`, `-ra4`), `balanced-ra4`, ubatch 1024; Studio's sampling;
    a long prompt; KL of the presets and the candidates (quality-exact with read-ahead must equal quality-exact);
  - `fn`: Flash-Next presets, its read-ahead against rev 38's, reuse off, read-ahead in quality;
  - `ink`: Inkling-2-Mini at 32k; `kl`: Flash-Next's preset KL.
- `fn-rev38-test.sh` is `fn-rev37-test.sh` with the rev 38 fixes (governor reset after a killed row, room for the
  perplexity tool's logits in NemoChonk's KL runs, no 4-layer windows), about 2.5 hours.
- `fn-rev37-test.sh` tests everything so far in about 3 hours. `FN_PARTS="ink fn long kl nc"` picks the parts:
  - `ink`: Inkling-2-Mini at 32k and 128k as Studio starts it;
  - `fn`: the Flash-Next presets, warm start, GPU replay, the USB copy and the MTP head if found;
  - `long`: Studio's quality launch on a long prompt with and without the vision projector, and quality-exact with
    token-major and layer-major prompts (the replies must be identical);
  - `kl`: the KL divergence of the presets, and of layer-major against token-major prompts (must be ~0);
  - `nc`: NemoChonk-Nano (`FN_NEMOCHONK=FILE`): three questions with known answers, the presets, layer-major prompts,
    the USB copy and the KL divergence.
- `fn-rev36-test.sh` tests rev 36 in about 50 minutes:
  - Inkling-2-Mini at 32k, 64k and 128k as Studio starts it;
  - Flash-Next quality as Studio starts it (q8_0 KV, 9 checkpoints, vision projector) on a
    long prompt, with and without `--moe-vision off` and with layer-major prompts;
  - the layer-major KL check, also without the copy skipping.
- `fn-rev35-test.sh` tests rev 35 in about 50 minutes:
  - Inkling-2-Mini at 32k, 64k and 128k context, and in NVMe mode for comparison;
  - Flash-Next at 64k (preset cap) and 128k;
  - the MTP head, if installed;
  - the KL divergence checks.
- `fn-rev34-test.sh` tests rev 34, in about an hour:
  - the CPU boost and the one-wait readbacks against the old behaviour;
  - the GPU replay;
  - warm start;
  - layer-major prompts on a ~9,500-token prompt;
  - MTP drafting, if an MTP head is found;
  - the KL divergence checks.

  `FN_SKIP_SPEED=1` runs only the MTP rows and the checks.
- `fn-rev32-test.sh` tests every rev 32 change: prompt batch 2048 against 1024 for quality,
  the routing cap and protection (speed and KL divergence), the GPU replay (its replies and
  KL divergence must match the runs without it), quality-exact with a USB copy, and the
  CPU governor `performance` against the default. It takes about 2.5 hours, asks for your
  sudo password once for the governor rows (`FN_CPU_GOV=0` skips them), and packs its
  results into one archive.
- `fn-rev27-test.sh` is the older regression test, about 45 minutes.
- `fn-rev28-test.sh` (with `FN_MIRROR=/folder/with/copies`) tests a second drive. It runs
  `fn-disk-test.py`, compares the copy byte for byte, then measures the presets with and
  without the copy.
- `fn-log-summary.sh` reads a llama-server log (by default the newest one Unsloth Studio
  wrote) and prints the settings, each request's speed, the decode breakdown, and anything
  that differs from the board runs (KV type, slots, a small expert cache, memory running low).
- `fn-rev30-test.sh` measures the rev 30 presets, quality-exact, the mirror
  together with routing, and a 5000-token prompt with `--nvme-ubatch 4096`.
- `fn-rev29-test.sh` measures substitution routing: speed with B = 1 and 2, q8_0 KV, a long
  prompt with `--nvme-ubatch 4096`, and the KL divergence of each.
- `fn-all.sh` covers Inkling-2-Mini, Flash-Next and Qwen3.8-27B.
- `fn-bench.sh` holds the individual modes.

## Status

This project has been built and tested on exactly one board: a BC-250, CachyOS, RADV Mesa
26.3 and cyan-skillfish-governor. Your board is probably very similar, but it is your
board. If yours disagrees, [open an issue](https://github.com/hojnikb/llama.cpp-bc250/issues) with the results
archive of `./fn-rev41.5-test.sh` attached: board results are how defaults get changed around here.
Rev 42 keeps the defaults of rev 41.5. Its speeds are confirmed on the board; the KLDs are still open there: `FN_PARTS="kl" ./fn-rev41.5-test.sh`.

These are not official llama.cpp or AMD releases. Nobody at AMD or Sony was consulted,
and the board has not been asked how it feels about any of this.

## Credits

This project stands on other people's work. It borrows ideas from all of the projects
below. Code from llama.cpp is in it, and since rev 34 the layer-major prompt code ported
from tandem.cpp (MIT).

- **[llama.cpp](https://github.com/ggml-org/llama.cpp) and ggml** (ggml-org and
  contributors): the whole base. That includes the MoE expert cache (`llama_moe_cache`)
  that the NVMe streaming grew out of, the Vulkan backend, and `llama-server`.
- **[tandem.cpp](https://github.com/ewhacc/tandem.cpp)** (ewhacc, MIT): layer-major prompt
  processing (ported in rev 34), and the ideas for warm start (the hot list), the Qwen3.8 MTP
  head, and reading a layer's routing results back in one go (rev 33/34).
- **[N3komata](https://github.com/nyacom/n3komata)** (nyacom): the llama.cpp fork that
  first streamed Qwen3.8 Flash-Next from the SSD on this board. Ideas taken from it:
  - Dynamic K with its mass measured against the model's own top-K weight;
  - presets with context and thinking caps;
  - O_DIRECT expert reads;
  - its numbers, the bar the early revisions chased.

  No N3komata code is in these patches; the NVMe mode is a rewrite on upstream's cache.
- **[AIEngineOnSmallUniMem](https://github.com/LaRazaDelSol/AIEngineOnSmallUniMem)**
  (LaRazaDelSol): a Flash-Next engine for the PS5's sibling hardware. Ideas taken from it:
  - substitution cache-aware routing, and its measure of displaced router weight (rev 29);
  - routing only in the MTP draft (rev 29);
  - the ridge-corrected read-ahead predictor (rev 30; it brought no speed here and was removed in rev 42);
  - the idea to try a q8_0 KV cache and bigger prompt batches.

  Written anew here for llama.cpp; no code copied.
- **[PreonStar](https://github.com/Trecto34/PreonStar)** (Trecto34): its fused Inkling-2
  kernels and its barrier measurements on the BC-250 showed which Inkling ops were worth
  fusing in llama.cpp (SITU, the short convolution, the loop gate, the depth mix).
- **[cyan-skillfish-governor](https://github.com/filippor/cyan-skillfish-governor)**
  (filippor): the GPU clock governor that `--gpu-boost` talks to over D-Bus.
- **[Unsloth Studio](https://github.com/unslothai/unsloth)**: the app this build drops
  into, and whose launcher it has to get along with.
- **Mesa RADV**, for driving a GPU that was never meant to be sold on its own.

## License

MIT, the same as llama.cpp. See [LICENSE](https://github.com/hojnikb/llama.cpp-bc250/blob/main/LICENSE).
