# Changelog

[llama.cpp-bc250](https://github.com/hojnikb/llama.cpp-bc250) · [project page](https://hojnikb.github.io/llama.cpp-bc250/)

Each revision was measured on the BC-250 before its changes became defaults. The full
measurements are in [docs/technical.md](docs/technical.md).

## rev 42 — llama.cpp b13666, the patches tidied up (2026-12-23)
No new features and the same defaults as rev 41.5. **Speed, memory and stability confirmed on the board; the KLDs
were measured in the sandbox only.**

- **Base:** llama.cpp b13586 → **b13666** (80 commits). Of use here: a faster and more exact path for the small matrix product in
  NemoChonk's delta-net layers (#35102), the mat-vec path for the experts of short prompts (#27332), faster short-row lookups (#34419).
- **Six patches by subject** instead of eighteen by revision, about 15% fewer changed lines in total.
- **Removed**, because the board showed no gain:
  - the fitted read-ahead predictor (`--moe-predictor`, `fn-pred-calibrate.sh`, `fn-pred-fit.py`): better guesses, same speed in
    both board runs. **A command line with `--moe-predictor` now fails to start:** delete the option.
  - two opt-in fusions for Inkling-2 (`LLAMA_ARG_MIX_NORM_FUSED`: neutral, `LLAMA_ARG_REL_BIAS_MV`: 6% slower);
  - `LLAMA_ARG_MIX_DIRECT`: upstream has the same layout now.
- **Board run** (fn-rev415-test-20261223-220635, 11 min, nothing killed), NemoChonk with Omko's IQ3_XXS and the USB copy:

  | | rev 41.5 | rev 42 |
  |---|---|---|
  | balanced | 28.7 tok/s | 30.3 (within the usual spread) |
  | between the layers, ms a token (3 rows) | 18.8 / 19.1 / 18.7 | 17.8 / 18.2 / 17.8 |
  | first prompt + reply, cold / default | 18.5 / 13.4 s | 18.3 / 13.4 s |
  | balanced, 1 / 2 drafts | 20.5 / 18.0 tok/s | 20.9 / 20.1 |
  | quality, 1 / 2 drafts | 11.0 / 9.4 | 10.6 / 9.9 |
  | lowest MemAvailable | 879 MiB | 890 MiB |

  About 1 ms a token less between the layers, in every row; which upstream change it comes from was not looked into.
- **Checks:** on the old base the cleaned-up code gives the same results as rev 41.5 in 14 of 14 runs. On b13666 only NemoChonk
  changes noticeably, because upstream's small product no longer rounds through f16 (docs/technical.md); its KLDs stay the same.

## rev 41.5 — rev 41.4's board results: warm start while idle by default, drafting does not pay (2026-12-23)
Rev 41.4 board run (fn-rev414-test-20261223-130236, 27 min, kernel 7.4.0, Omko's IQ3_XXS with a USB copy, ~21% of the reads). Four
drafting rows were stopped by the watchdog at 630–647 MiB available, nothing else.

| balanced, everyday requests | first prompt | first reply | prompt + reply | later replies |
|---|---|---|---|---|
| cold (2 runs) | 8.6 s | 12.4 tok/s | 18.9 s | 22.0 / 22.5 tok/s |
| `--moe-warm idle`, 10 s pause (2 runs) | 6.1–6.2 s | 17.4–17.6 | 13.4 s | 23.2 / 22.9 |
| the same, request almost at once (1 run) | 8.0 s | 13.3 | 17.6 s | 22.5 |

| MTP drafting | tok/s | drafts accepted | tokens a step | disk + other, ms per token kept |
|---|---|---|---|---|
| balanced (2 runs) | 28.4 / 28.0 | | 1 | 12.1 + 26.7 |
| balanced, 1 draft | 22.4 | 68% | 1.67 | 24.7 + 26.2 |
| balanced, 2 drafts (3 variants) | out of memory | | | |
| quality | 20.7 | | 1 | 26.3 + 28.1 |
| quality, 1 draft | out of memory | | | |
| quality, 2 drafts | 10.0 | 53% | 2.03 | 74.2 + 29.9 |

| KLD with the whole cache | single tokens | batches of 3 |
|---|---|---|
| balanced | 0.183 ± 0.011, 81.2% same top token | 0.193 ± 0.012 |
| quality | 0.064 ± 0.004, 87.8% | 0.067 ± 0.004 |

Findings:
- **The warm start while idle works:** 7.7 GiB in 8 s after the server is ready, 5.5 s less for the first prompt and reply. The lowest
  MemAvailable was 922–971 MiB, against 950–1026 cold.
- **Drafting does not pay.** The time that is not disk stays the same for each token kept, and the disk time doubles or worse.
  The drafting rows had a smaller cache (6.1 instead of 8.8 GiB), which adds to their disk time; drafting would need less of it
  than plain decoding to win.
- **Routing for small batches keeps the quality:** batches of 3 tokens are within the error of single tokens.
- Balanced's KLD was 0.207 in rev 41.3, with a 6.1 GiB cache; with the cache a server has it is 0.183.

Changes:
- **`--moe-warm idle` is the default** (was `save`). `--moe-warm save` is the old behaviour. Measured with NemoChonk only.
- **Drafting's memory is counted** (confirmed on the board, see below). The launcher now keeps room for the draft context: the
  hidden states of a logical batch, its K/V and the bigger compute buffers (400 MiB with NemoChonk at 64k).
- **With drafts the cache does not grow beyond its start size** (confirmed as well). The compute buffers of a prompt stay
  allocated then, but until the first prompt writes to them they count as available, and the cache grew into them.
- `scripts/fn-rev41.5-test.sh` (fn-bench.sh rev415, ~15 min): the default warm start, the drafting rows that ran out of memory.
- README: the new KLDs, the warm start and the drafting results.

Board run of rev 41.5 (fn-rev415-test-20261223-153006, 12 min, nothing killed):

| | tok/s | drafts accepted | lowest MemAvailable |
|---|---|---|---|
| balanced | 28.7 | | 879 MiB |
| balanced, 1 / 2 drafts | 20.5 / 18.0 | 65% / 58% | 1293 / 1381 MiB |
| quality, 1 / 2 drafts | 11.0 / 9.4 | 71% / 58% | 1142 / 1300 MiB |

- The default warm start: prompt + first reply 13.4 s against 18.5 s without it (17.7 against 12.8 tok/s in the first reply).
- The cache stayed at its start size (5.5–5.7 GiB) with drafts. All four drafting set-ups are slower than plain decoding.

## rev 41.4 — rev 41.3's board results: the defaults stay; warm start while idle, groundwork for MTP drafting (2026-12-23, board results in rev 41.5)
Rev 41.3 board run (fn-rev413-test-20261223-003634, 44 min, kernel 7.4.0, Omko's IQ3_XXS with a USB copy, ~20% of the reads). No
watchdog kills, lowest MemAvailable ~990 MiB.

| row | KLD | same top token | tok/s | fixed text, ms a token (at a steady disk) |
|---|---|---|---|---|
| quality: 4–8 experts at 80%, bias 0.5, read-ahead 2 | 0.067 ± 0.004 | 89.2% | 20.6 | 107.7 (97) |
| the same once more | 0.065 | 88.2% | 18.1 | 98.3 (99) |
| read-ahead 3 | 0.065 | 89.0% | 18.4 | 97.9 (99) |
| read-ahead 4 | 0.065 | 88.0% | 18.7 | 102.6 (105) |
| 4–8 experts at 90% | 0.051 ± 0.003 | 89.0% | 16.0 | 126.9 (115) |
| 5–10 experts at 90% | 0.046* | 88.6% | 14.5 | 93.5* |
| 5–10 at 90%, read-ahead 3 | 0.044* | 89.0% | 14.4 | 117.1* |
| balanced (bias 1) | 0.207 ± 0.013 | 80.4% | 28.7 | 65.2 (54) |
| balanced, bias 0.5 | 0.184 ± 0.011 | 81.6% | 27.4 | 66.5 (64) |

\* with an 8.7 GiB cache; the other KLD rows had 6.1 GiB (see Changes).

| warm start (balanced, everyday requests, two pairs) | first reply | ready after | launch to the end of the first reply |
|---|---|---|---|
| off | 12.8 tok/s | 9.9 s | 28.3 s |
| `--moe-warm on` | 16.7 | 16.1 s | 30.1 s |

Findings:
- **None of the four options became a default.** Read-ahead 3 and 4 gain neither speed nor KLD. More experts lower the KLD for
  17–25% less speed (`--moe-dynamic-k 4:8:0.9` is the better of the two). Balanced with bias 0.5 gives 11% less KLD for ~5%
  less speed; quality with bias 1 (24.9 tok/s, 0.097) is the better middle.
- **The warm start works, but loading before the server answers costs what it saves.**
- Two equal rows were 20.6 and 18.1 tok/s: differences under ~10% between rows of three replies mean nothing.
- The disk had six slow spells of 10–60 s (2–4 times the usual time per missed expert), mostly under constant reading.
  The USB drive's share rose in them, so it is mainly the M.2 drive; the cause is not known.

Changes (**sandbox-tested, not run on the board yet**; the defaults are those of rev 41.3):
- **`--moe-warm idle`**: llama-server answers at once and reads the hot list into free cache slots while it has no request, 32
  experts at a time (~0.1 s). A request goes first; the rest follows in the next pause, into slots that are still free.
- **Groundwork for MTP drafting** (`--nvme-spec --spec-type draft-mtp`; Omko's files have the head built in): substitution
  routing and read-ahead used to work on single tokens only, so every batch that checked drafts lost both.
  `--moe-spec-tokens N` extends them to batches of up to N tokens; the default is the draft length + 1 with `--nvme-spec`,
  else 1. In the sandbox, batches of 2–4 tokens have the KLD of single tokens (quality 0.089–0.090 against 0.093, balanced
  0.101 against 0.102, small random model), and with every substitution blocked the output is identical.
- **The KLD runs use the whole cache.** The elastic cache only grew when prompts needed more compute memory than decoding. With
  one token per batch they need the same, so those runs stayed at 6.1 GiB with 3.6 GiB free and substituted a little more
  than a server does. Servers were not affected.
- One log line for an MTP block that is not loaded, instead of 27 "unused tensor" warnings.
- `scripts/fn-rev41.4-test.sh` (fn-bench.sh rev414, ~45 min): MTP drafting, the idle warm start, KLD.
- README: the new results; Omko's files do contain an MTP head.

## rev 41.3 — rev 41.2's board results: Omko's IQ3_XXS recommended, quality adjusted for 3-bit quants (2026-12-22, board results in rev 41.4)
Rev 41.2 board run (fn-rev412-test-20261222-173907, 44 min, kernel 7.4.0, USB copies of both models, ~20% of the reads).
Smoke 3/3 with both files, no watchdog kills. om3 = Omko's IQ3_XXS (41.4 GB, its MTP head is not loaded), nc = UD-Q4_K_XL:

| row | ms a token | tok/s | KLD | same top token | fixed text, ms a token |
|---|---|---|---|---|---|
| nc balanced | 54.0 | 18.5 | 0.182 ± 0.012 | 81.4% | 84.4 |
| nc quality | 72.4 | 13.8 | 0.077 ± 0.007 | 86.3% | 132.2 |
| **om3 balanced** | **34.1** | **29.3** | 0.204 ± 0.012 | 79.8% | 53.4 |
| **om3 quality, route bias 1** | **40.1** | **24.9** | 0.097 ± 0.007 | 85.9% | 73.2 |
| **om3 quality, route bias 0.5** | **49.9** | **20.0** | **0.067 ± 0.004** | **87.8%** | 97.0 |
| om3 exact routing | | | 0.032 ± 0.002 | 91.8% | 222.7 |

| long prompts | prompt | decode | cache start / most | lowest MemAvailable |
|---|---|---|---|---|
| nc 64k quality, ~9,500 tokens | 163 tok/s | 85.4 ms | 4976 / 7472 MiB | 1026 MiB |
| om3 64k quality (bias 1), ~9,500 tokens | **196** | **43.8** | 6203 / 8659 | 1035 |
| nc 128k balanced, ~16,300 tokens | 211 | 62.5 | 3940 / 7108 | 1017 |
| nc 256k balanced, q4_0 K/V, ~16,300 tokens | 210 | 80.1 (101 and 66) | 2365 / 6477 | 844 |

Findings:
- **A smaller quant is worth more than estimated**: experts of 2.4 instead of 3.2 MiB, and 3,600 instead of 2,300 of them in
  the cache.
- **The cache now fills the free memory** (7.1–7.5 GiB at 64k and 128k, was 5.9–6.0). Replies of 64 tokens after a long
  prompt are too short to gain from it: 91.5 → 85.4 ms at 64k, the same at 128k.
- **128k decoding did not go back to rev 41's 20.9 tok/s, and the cache's limit was not the reason.** Before a second prompt
  layer-major takes 2.6 GiB back from the cache (default order 1.8), so the reply after it misses more.
- The 844 MiB at 256k was a dip of a few seconds in one prompt, probably the desktop's lock screen starting (252 MiB in
  the memory report at the end); the next prompt stayed above 1.2 GiB.
- Q4's short chats were slower than in rev 41 (18.5 and 13.8 against 21.6 and 16.1 tok/s). The first reply missed the same
  experts in both runs with a slower disk, later replies differ in their text, and quality on the fixed text is unchanged
  (132.2 ms, as in rev 40).

Changes:
- **NemoChonk's quality preset uses route bias 0.5 instead of 1 when the experts are under 3.5 bits a weight** (IQ3_XXS:
  3.15). That keeps its KLD at the level it has with the 4-bit experts. `--moe-route-bias 1` gives the faster 24.9 tok/s.
- Omko's IQ3_XXS is the recommended file for the board. Its IQ1_M was not tested.
- README: NemoChonk's current speeds by quant and preset. The explanation for the slower decoding at 128k is corrected.
- `scripts/fn-rev41.3-test.sh` (fn-bench.sh rev413, ~45 min, added after the release): four options for Omko's IQ3_XXS that
  need only flags: read-ahead 3 and 4 and up to 10 experts in quality, bias 0.5 in balanced, the warm start.

## rev 41.2 — rev 41.1's board results: layer-major prompts by default for NemoChonk; Omko's quants in the test (2026-12-22, board results in rev 41.3)
Rev 41.1 board run (fn-rev411-test-20261222-121649, 40 min, unsloth UD-Q4_K_XL, USB copy ~20% of the reads, desktop session
running). Smoke 3/3, no watchdog kills.

| row | prompts, default order → layer-major | decode | lowest MemAvailable |
|---|---|---|---|
| 32k, ~9,500 tokens (quality) | 93 (rev 41) → **167** tok/s | 99.4 ms | 1104 MiB |
| 64k, ~9,500 tokens (quality) | 92.5 → **164** | 93.5 → 91.5 ms | 1133 |
| 128k, ~16,300 tokens (balanced) | 80 (rev 41) → **213** | 47.8 (rev 41) → 62.0 ms | 1158 |
| 128k with q4_0 K/V | **214** | 64.2 ms | 1027 |
| 256k with q4_0 K/V, ~16,300 tokens | **213** | 65.7 ms | 1146 |
| 64k, second turn of a chat (balanced) | 84 tokens processed again, first token after 5.4–5.5 s | 64.8 ms | 1140 |
| 32k / 64k with the read-ahead | 150 / 138 | 95.0 / 93.0 ms | 1131 / 1148 |

Recall (five codes out of a ~7,800-token list): 5/5 with q8_0 and with q4_0 K/V.

Findings:
- **Rev 41.1's memory fix works**: no layer-major row went under 1 GiB.
- **The cache left memory unused.** With the prompt room it could grow only by the size of the prompt's compute buffers.
  Layer-major prompts need small ones, so it stopped at 5.9–6.6 GiB while 2.1–3.3 GiB stayed free during decoding
  (default order: 7.3 GiB of cache, 1.1 GiB free).
- **The read-ahead lost again**: slower than without it at 32k and at 64k.

Changes:
- **Layer-major prompts are on by default for NemoChonk** (with the prompt room). `--moe-layer-major 0` turns them off.
- **The cache may grow to its full capacity while decoding**, and leaves ~1.15 GiB free as before. Expected from the board's
  figures: about 7.3 GiB at 64k (was 6.0) and 6.9 at 128k (was 5.9).
- The read-ahead is removed, with `FLASHNEXT_LM_READAHEAD_MIB` and `FLASHNEXT_LM_THREADS`.
- A context above 64k keeps 2 GiB of cache at the start instead of 3 with layer-major prompts, so more of a very long
  context is granted. `-c 262144` needs `-ctk q4_0 -ctv q4_0`; with q8_0 it becomes ~249k.
- fn-bench.sh rev412 and `scripts/fn-rev41.2-test.sh` (~1 h): the new defaults, and
  [Omko's](https://huggingface.co/omko-ai/NemoChonk-Nano-95B-A7B-Preview-llama_cpp-GGUF) IQ3_XXS and IQ1_M against UD-Q4_K_XL:
  speed on the same prompts, KLD and top-1 on the same text, with the quality preset, quality with half the substitution
  bias, and balanced.
- Sandbox: a test model with IQ3_XXS and IQ1_M experts and a built-in MTP block, as Omko ships them, runs in NVMe mode; the
  IQ3_XXS one gives identical replies in the default order and layer-major (exact routing).

## rev 41.1 — rev 41's board results: layer-major prompts without running out of memory (2026-12-22, board results in rev 41.2)
Rev 41 board run (fn-rev41-test-20261222-100417, 36 min, unsloth UD-Q4_K_XL, USB copy ~20% of the reads, desktop session
running). Smoke 3/3. The watchdog killed nine servers, every one with layer-major prompts and read-ahead.

| row | ms a token | prompts | lowest MemAvailable |
|---|---|---|---|
| balanced (prompt room, the default) | **46.3** (21.6 tok/s) | | 1048 MiB |
| balanced without the room | 67.1 (14.9) | | 1608 |
| quality | **62.1** (16.1) | | 970 |
| 32k, ~9,500-token prompt (quality) | 96.2 | 93.0 tok/s | 1028 |
| the same, layer-major without read-ahead | 86.5 | **169.1** | 750 |
| 128k, ~16,300-token prompt (balanced) | **47.8** (20.9) | 79.5 | 1106 |
| layer-major with read-ahead (32k, 64k, 128k, 256k, recall, second turn) | | 118 at 64k, 163–165 at 128k and 256k (first prompt only) | killed |

Findings:
- **Layer-major order is the gain**: +82% on a 9,500-token prompt (56 s instead of 103).
- **The memory was given out twice.** The cache made room for the read-ahead (1 GiB) and the streams carried between the
  layers (334 MiB at 9,500 tokens), but neither was in use yet, so Linux still counted it as available when the compute
  buffers grew a moment later. Without read-ahead only the streams were counted twice, hence 750 MiB.
- **The read-ahead read twice what it used** (51.5 GiB read, 24.3 used). 12 of NemoChonk's 40 layers have no experts, and
  at each of them it started the next layer over; and it dropped the experts that only later parts of the prompt use.

Changes:
- Layer-major prompts: memory promised to the prompt but not allocated yet counts as used; the upload buffer gets its full
  size at the start. Replayed with the board's figures, the lowest point at 32k, 64k and 128k is 1152 MiB (before what the
  accounting can't see, ~200 MiB on earlier runs).
- **The read-ahead is off by default.** `FLASHNEXT_LM_READAHEAD_MIB=1024` turns it on. It no longer starts over at layers
  without experts, and keeps what it read for the later parts of the prompt until the space is needed.
- Layer-major prompts stay opt-in (`--moe-layer-major 1`) until the board shows they keep about 900 MiB free.
- fn-bench.sh rev411 and `scripts/fn-rev41.1-test.sh` (~50 min): the killed rows again, the read-ahead last.
- The programs find their libraries in their own folder. Before, `./llama-server` only started from inside the folder (Studio
  was not affected).
- Sandbox: identical replies for the default order and layer-major with exact routing; the ring stress-tested with random
  layers, batches and failing reads (143 GB compared, no wrong byte).
- README: NemoChonk's results by revision.

## rev 41 — rev 40.3's board results: the prompt room by default, layer-major prompts with read-ahead, b13586 (2026-12-22, board results in rev 41.1)
Rev 40.3 board run (fn-rev403-test-20261221-230440, 95 min, unsloth UD-Q4_K_XL, USB copy ~20% of the reads, desktop
session running). Smoke 3/3, no watchdog kills, one CPU split per decode step in every row.

NemoChonk server rows (client ms a token; the lowest MemAvailable of any row with the room was 953 MiB):

| row | without the room | with `--moe-prompt-room on` | change |
|---|---|---|---|
| balanced | 56.8 (17.6 tok/s) | **47.9** (20.9) | **−16%** |
| quality | 101.9 (9.8) | **81.0** (12.3) | **−21%** |
| Studio's sampling (balanced) | 64.8 | 62.5 | −4% |
| 32k, ~9,500-token prompt (quality), 64-token reply | 91.4, prompts 66.7 tok/s | 90.0, **prompts 95.6 tok/s** | prompts +43% |
| the same with 2048-token prompt batches | | 85.0, prompts 67.0 | −7% |
| the same, 256-token reply | 95.9 | **70.7**, prompts 93.8 | **−26%** |
| 128k, ~16,300-token prompt (balanced) | 69.7, prompts 76.4 | **52.1** (19.2 tok/s), prompts 78.6 | **−25%** |

Findings:
- **The room is safe now**: the margin never had to grow past its 256 MiB, and no row came near the watchdog's 700 MiB.
- **A second turn is cheap**: after a 9,500-token prompt, the next turn processed 84 tokens again; first token after 5.7 s.
- **Rev 40.3's indexer chunks were a mistake.** The changelog promised less memory at long contexts; the board used
  **720 MiB more** at 128k (compute buffers 3464 MiB with the chunks, 2744 without). Every chunk's view of the
  attention mask was copied to the GPU on top of the whole mask. Done right it would save about 200 MiB, so the chunks are gone.
- A 9,500-token prompt still read all 44.6 GiB of experts three times (batches of 4096, 1370 and 4092 tokens; 27–36 s each).

Changes:
- **The prompt room is on by default for NemoChonk** with the elastic cache on shared memory.
  `--moe-prompt-room {auto,on,off}`. If 4096-token prompt batches would leave the cache under 2 GiB at the start, the
  launcher uses 2048.
- **Layer-major prompts for NemoChonk, with read-ahead** (`--moe-layer-major 1`, still opt-in). A prompt goes through
  one layer in ubatches of 1024 tokens (2048 up to 32k of context), then through the next, up to 16384 tokens at a time,
  so each expert is read once.
  - While the GPU computes a layer, reader threads fetch the next layer's experts into a ring (a quarter of the cache, at
    most 1 GiB, taken from the prompt room; `FLASHNEXT_LM_READAHEAD_MIB=N`, 0 = off), also from the USB copy.
  - The smaller ubatches need less compute memory: about 2.3 GiB instead of 3.6 at 64k (GPU and host, with the 816 MiB
    of expert copies that layer-major keeps for one layer; computed for the real model, not measured on the board).
  - The compute buffers are sized for all windows before the first one runs. Before, a growing buffer threw away the
    experts it held and the first layers were read again.
  - The server no longer cuts a layer-major prompt 2052 tokens before its end; the cut 4 tokens before the end stays.
- NemoChonk's indexer scores the whole batch at once again; `FLASHNEXT_INDEXER_CHUNK` is gone.
- **Rebased onto llama.cpp b13586** (47 commits). New there: `--kv-offload-dir`, which keeps the K/V of sparse-attention
  layers in a mapped file, and an expert cache warmup, left out because it belongs to the cache this project replaces.
- `--version` shows the right build again.
- fn-bench.sh rev41 and `scripts/fn-rev41-test.sh` (NemoChonk only, ~2.5 h): the new defaults; layer-major with and
  without read-ahead at 32k, 64k and 128k; q4_0 K/V at 128k and 256k; the K/V file; a recall check (five codes hidden in a
  9,500-token list) with q8_0 and q4_0 K/V.

K/V types (sizes are computed, the noise is measured on random data; the board test measures q4_0):

| K/V and indexer | 64k | 128k | 256k | 1M | noise power / signal |
|---|---|---|---|---|---|
| q8_0 (the default) | 340 MiB | 680 | 1360 | 5440 | 0.00003 |
| q4_0 | 180 | 360 | 720 | 2880 | 0.0074 |
| 4-bit keys, 2-bit values ("K4V2") | 144 | 288 | 576 | 2304 | 0.12 for the values |

NemoChonk keeps K/V for 8 of its 40 layers only, so K4V2 would save 72 MiB at 128k over q4_0 for about 17 times the
noise in the values. Not implemented. The prompt's compute buffers are the larger cost of a long context, and
layer-major prompts are what shrinks those.

## rev 40.3 — rev 40.2's board results: a margin for prompts; context work (2026-12-21, board results in rev 41)
Rev 40.2 board run (fn-rev402-test-20261221-192638, 69 min, unsloth UD-Q4_K_XL, USB copy, desktop session running).
Smoke 3/3, one CPU split per decode step in every row.

NemoChonk server rows (client ms a token, mean of 3 runs; exit decode per token; lowest MemAvailable):

| row | without the room | with `--moe-prompt-room on` | change |
|---|---|---|---|
| balanced | 66.5 (15.1 tok/s), 88.8, 1650 MiB | **50.8** (19.7), 65.8, 837 MiB | **−24%** |
| quality | 84.8 (11.8), 109.1, 1205 MiB | **63.3** (15.8), 85.6, 901 MiB | **−25%** |
| Studio's sampling (balanced) | 64.0 (15.6), 77.7 | 56.3 (17.8), 70.8 | −12% |
| 32k, ~9,500-token prompt (quality), 64-token reply | 90.2, prompts 66.5 tok/s, 768 MiB | 78.5 (two requests), then killed | −13% |
| the same, 256-token reply | 81.7 | killed in its first request | |
| the same with 4096-token prompt batches | | 86.9, **prompts 94.2 tok/s**, 865 MiB | prompts +42% |
| 128k, ~16,300-token prompt (balanced) | 72.5, prompts 73.7, compute buffers 2744 MiB | killed in its first request | |

Findings:
- **The room works for decoding:** the cache grows by the whole room (balanced 5872 → 7584 MiB) and keeps it;
  ~500 experts moved before shrinks in each row (27–84 ms in all); the expert I/O falls by a quarter to a third.
  (The plain rows were slower than in rev 40.1 — balanced 66.5 against 56.3 ms — with more expert I/O: 59 against
  41 ms; the disk state varies between runs.)
- **Long prompts went ~200 MiB lower than the room accounted for.** The cache gave back exactly what the compute
  buffers grew by, leaving low + 128 = 896 MiB, and MemAvailable then fell to 690–698 within seconds (the watchdog
  kills at 700): memory the graph allocator does not see (Vulkan's own scratch, context checkpoints of 54 MiB).
- **4096-token prompt batches:** prompts 42% faster (every expert is read once per batch, half as often), decoding the
  same; the larger compute buffers (3124 MiB at 32k) came out of the cache through the room.
- The memory report: 14.0 GiB available at the start; the desktop held ~0.6 GiB (plasmashell 263, kwin 143 MiB).

Changes:
- **A margin for prompts.** When the compute buffers grow, the room keeps `low + 128 MiB + margin` free (margin
  256 MiB to start; `FLASHNEXT_PROMPT_ROOM_MARGIN_MIB`). The monitor records the lowest MemAvailable during each
  prompt; if it went under low + 128 MiB, the margin grows by the shortfall (at most 1 GiB), logged as "the prompt went
  down to N MiB available, margin A -> B MiB".
- **NemoChonk's indexer in chunks.** The DSA indexer scores 512 query tokens at a time (`FLASHNEXT_INDEXER_CHUNK=N`,
  0 = the whole batch), so the scores of one chunk (n_kv × 512 floats) are live at a time instead of n_kv × the
  batch (1 GiB at 128k with 2048-token batches). The selected keys are the same: the sandbox's replies were identical,
  and its compute buffers at 16k went from 206 + 202 to 170 + 106 MiB (GPU + host).
- **With the room on, NemoChonk gets 64k and 4096-token prompts.** The context cap becomes 64k (Studio's 64000 is
  used as asked) and the prompt batch 4096 up to 64k of context. The launcher reserves the larger compute buffers at
  start (1.4 GiB more at 32k, 2 GiB at 64k) and adds as much to the elastic cache's extra capacity, so the cache starts
  smaller and grows back once the first prompt has freed them. `--nvme-ubatch` and `--nvme-ctx-cap` still decide.
- fn-bench.sh: `FN_REQ_FOLLOWUP=1` sends a second turn of the same chat after each request (prompt, reply, a short
  question, with the prompt cache on) and records how many tokens the server processed again and the time to its first
  token. In the sandbox the second turn processed 84–89 tokens of ~2,600: the prompt cache and the context checkpoints
  already restore NemoChonk's recurrent state.
- fn-bench.sh rev403 and `scripts/fn-rev40.3-test.sh` (NemoChonk only, ~2.5 h): balanced, quality and Studio's sampling
  with and without the room; 32k long prompts without the room, with it (4096-token batches), with it and 2048-token
  batches, and with 256-token replies; 128k without and with the room and without the indexer chunks; second turns
  after a 9,500-token prompt with and without the room. The memory summary shows the margin.

## rev 40.2 — rev 40.1's board results: the prompt room gives back exactly what is needed (2026-12-21, board results in rev 40.3)
Rev 40.1 board run (fn-rev401-test-20261221-173351, 62 min, unsloth UD-Q4_K_XL, USB copy ~20% of the reads, desktop
session running). Smoke 3/3, no watchdog kills, one CPU split per decode step in every row: the bank cap works.

NemoChonk server rows (client ms a token, mean of 3 runs; exit decode per token; lowest MemAvailable):

| row | without the room | with `--moe-prompt-room on` | change |
|---|---|---|---|
| balanced | 56.3 (17.8 tok/s), 71.0, 1479 MiB | 53.6 (18.7), 68.5, 1135 MiB | −5% |
| quality | 92.3 (10.8), 124.5, 1081 MiB | **80.3** (12.5), **100.6**, 1045 MiB | **−13%** |
| Studio's sampling (balanced) | 66.8, 77.5 | 66.4, 78.3 | 0 |
| 32k, ~9,500-token prompt, 64-token reply (quality) | 86.8, 131.3, 798 MiB | 94.7, 141.4, 774 MiB | +9% |
| 128k, ~16,300-token prompt (balanced, 1 run) | 74.9, 111.1, cache 4096 MiB | 92.4, 120.5, cache up to 6832 | +23% |
| fast (substitution routing, the rev 40.1 default) | **46.6** (21.5 tok/s), 61.4 | | |

Fixed text: exact 390.7 ms, fast 74.9 (KL 0.384), balanced 88.3 (KL 0.198).

Findings:
- With the room the cache grew by the whole room (balanced 5760 → 7488 MiB, quality 5168 → 7312) and expert I/O fell
  (quality 92.8 → 67.5 ms a token).
- **Long prompts lost more than that.** Before every prompt the cache gave back the whole room (quality: 7312 → 5344
  MiB, 2288 → 1671 slots); a shrink drops the top slots, which are the ones grown last and hold the experts decoding
  used most recently; and the regrow (one ~2 GiB step a request) stalled a decode step (between tokens +1 to +7 ms a
  token on average). A 64-token reply does not repay it.
- Prompts are read-bound: at 2048 tokens a batch uses nearly every expert of every layer, which are read once per
  batch (32k prompts 66.7 tok/s, 128k 75 tok/s).
- The memory report: 15452 MiB total, 14.0 GiB available at the start; the desktop held ~0.9 GiB (plasmashell 369,
  kwin 242, konsole 98, kded6 88, Xwayland 76 MiB); 263 MiB were in swap by the end.

Changes (the room stays opt-in):
- **Exact give-back.** ggml-alloc calls a new grow callback (`ggml_backend_sched_set_grow_callback`) with the bytes the
  compute buffers are about to grow by, before reallocating them; the cache gives back what MemAvailable lacks for
  that (low mark + 128 MiB), after the scheduler has synchronized. Nothing is given back before a prompt any more, and
  growths under 16 MiB (the decode graph as the context fills) are left to the monitor. No growth during prompts, as
  in rev 40.1.
- **Compaction before a shrink.** The experts in the slots a shrink retires are ranked by their decayed CRF (the
  cache's own recency and frequency value) and moved into the lowest-valued slots below the cut (empty ones first), as
  long as they are worth more; one batched in-buffer copy per bank (`ggml_backend_vk_buffer_copy_regions`).
- **Growth allocated ahead.** When the monitor decides to grow while a ubatch runs, it allocates the sparse blocks in
  its own thread first (`ggml_backend_vk_sparse_buffer_spare`: the driver clears the memory there); the next ubatch
  only binds them. Unused blocks are freed when the growth does not happen or memory is needed.
- The resize log lines give their time; the exit log adds "N ms resizing, M experts moved before shrinks".
- fn-bench.sh rev402 and `scripts/fn-rev40.2-test.sh` (NemoChonk only, ~1.5 h): balanced, quality and Studio's sampling
  with and without the room; 32k long prompts with 64- and 256-token replies with and without the room; a 4096-token
  prompt batch with the room (exploration); 128k with and without the room. `FN_PARTS="speed long kl"` adds the KL
  runs. The memory summary adds "resize/moved".

Sandbox (lavapipe): moved experts read back identical to the model's (`FLASHNEXT_DEBUG_COMPACT=1`: 160 moves checked,
all banks match); a growth with the blocks allocated ahead took 0 ms to bind.

## rev 40.1 — rev 40's board results: the prompt room fixed, fast with routing (2026-12-21, board results in rev 40.2)
Rev 40 board run (fn-rev40-test-20261221-125034, 64 min, unsloth UD-Q4_K_XL, USB copy ~20% of the reads). Every row
with `--moe-prompt-room on` failed; the rest ran normally.

NemoChonk, server rows (warm-up + 3 requests; tok/s as the client saw it, ms a token from the exit log):

| row | tok/s | ms/token (exit) | lowest MemAvailable |
|---|---|---|---|
| balanced | 18.7 | 68.8 | 1562 |
| quality / read-ahead 1 | 11.2 / 10.8 | 115.2 / 116.8 | 1517 / 1210 |
| fast with routing (`--moe-route-bias 1 --moe-cache-aware 3`) | **20.1** | **63.5** | 1705 |
| Studio's sampling, CPU / GPU (`-bs`) | 16.4 / 15.4 | 75.7 / 78.6 | 1730 / 1489 |
| long prompt (quality, 32k, ~9,500 tokens) | 11.8; prompts 66 tok/s | 129.8 | 911 |
| 128k (balanced, ~16,300 tokens) | 14.3; prompts 77 tok/s | 109.2 (cache 4080 MiB) | 1522 |
| any row with the prompt room | 1.3–2.0, then killed | | 81–556 |

NemoChonk, fixed text (2 × 512 tokens one at a time):

| run | ms/token | KL | same top token |
|---|---|---|---|
| exact | 380.8 | 0 | |
| quality | 132.2 (rev 39: 145.1) | 0.0728 | 88.6% |
| quality, read-ahead 1 | 134.1 | 0.0790 | 86.9% |
| "quality-lite" (`--moe-dynamic-k 4:8:0.7`) | 108.4 | 0.121 | 86.7% |
| quality-lite + `--moe-route-bias 0.5` | 138.8 | 0.089 | 86.1% |
| balanced | 96.2 (rev 39: 89.3) | 0.193 | 83.3% |
| fast with routing | 85.3 | 0.384 | 74.3% |

Findings:
- **The prompt room sent every decode step to the CPU.** Its 4 GiB of extra slot capacity made each cache bank (one
  tensor per expert matrix) larger than `maxStorageBufferRange` (4 GiB on RADV without 64-bit indexing). ggml-vulkan
  then refuses the expert ops, so the scheduler ran them on the CPU: "29 GPU + 29 CPU splits", 500–750 ms a token.
  The sandbox's lavapipe never got near the limit.
- **It also measured the room wrong and grew at the wrong time.** The room was taken from the first decode step
  (warm-up, empty context: 1718 MiB at 32k, 2742 at 128k), and the cache grew right after the first ubatch of a
  long prompt, whose compute buffers then grew with the context and the watchdog killed the server. Giving back
  `room × n_tokens/n_ubatch` before short prompts was also too little: a 318-token ubatch took most of the room.
- **fast with substitution routing is the fastest NemoChonk preset:** 63.5 ms a token against balanced's 68.8 (rev 39's
  plain fast: 108.2), 85.3 vs 96.2 on the fixed text, for twice balanced's KL (0.384, PPL ×1.41). That is what fast is
  for, and plain fast was slower than balanced: it becomes the default.
- Read-ahead 1 in quality: no gain on any measure. Read-ahead 2 stays.
- "quality-lite" lies between quality and balanced (108 ms, KL 0.121) slightly below the line joining them; not a
  preset for now. Route bias 0.5 is worse than quality on both counts.
- Studio's sampling on the GPU (`-bs`) is no faster (between tokens 11.6 vs 11.5 ms).
- `-c 65536` with balanced ran at 32k: the presets cap the context unless it is above 65536 (by design; Studio's
  64000 gets 32k in balanced).
- The same binary gave quality 145.1 → 132.2 and balanced 89.3 → 96.2 ms on the fixed text between rev 39's and
  rev 40's runs: about ±8% from run to run, so only larger differences count.

Changes:
- **Cache banks capped at the GPU's op limit.** The MoE cache asks ggml-vulkan for the largest tensor an op may read
  (new `ggml_backend_vk_max_tensor_bytes`: `maxStorageBufferRange`, or the buffer limit with 64-bit indexing) and plans
  at most that many slots per bank, logging "at most N slots" when it cuts. On the board that caps NemoChonk's cache
  at ~8 GiB (two banks); the plain plans (4–6.2 GiB) are below it.
- **Prompt room, fixed (still opt-in, `--moe-prompt-room on`):**
  - measured when the context is created: the decode graph at the full context is sized with
    `ggml_backend_sched_reserve_size` and the room is prompt reserve − that (logged as "compute buffers X MiB for
    prompts, Y MiB for decoding");
  - before the first ubatch of every prompt the cache gives back the whole room if MemAvailable would otherwise fall
    under 768 + 128 MiB;
  - no growth while a prompt runs, and the monitor's samples restart after each release.
- **fast for NemoChonk:** cache-aware rank 3 and substitution routing bias 1 unless `--moe-cache-aware` /
  `--moe-route-bias` say otherwise. Flash-Next's fast is unchanged.
- fn-bench.sh rev401 and `scripts/fn-rev40.1-test.sh` (NemoChonk only, ~1.5 h): balanced, quality and Studio's sampling
  with and without the room, the new fast, 32k and 128k long prompts with and without the room, KL of fast and
  balanced. The memory summary gets a "CPU sp" column (decode splits on the CPU: 1 is normal).
- The test logs where the memory is at the start and the end (page cache, shared memory/tmpfs, slab, swap, zram, the
  GPU's GTT, the five largest processes). `FN_DROP_CACHES=1` drops the page cache and compacts memory first (as root
  or through passwordless `sudo -n`; otherwise it says so and goes on). MemAvailable already counts the reclaimable
  cache, so expect tens of MiB from it; the report shows what else holds memory.

## rev 40 — rev 39's board results; the prompt room experiment (2026-12-21, board results in rev 40.1)
Rev 39 board run (fn-rev39-test-20261221-103219, 54 min, unsloth UD-Q4_K_XL, every row with the USB copy unless it
says otherwise; ~20% of the expert reads came from the copy). 3 of 3 smoke answers right.

NemoChonk, fixed text (2 × 512 tokens one at a time; KL against the exact run). This is the speed comparison:

| run | ms/token | rev 38.1 (no copy) | KL |
|---|---|---|---|
| exact (router's own experts) | 382.1 | 481.9 | 0 |
| quality-exact | 244.8 | 317.4 | 0.0350 |
| quality (read-ahead 2, the rev 39 default) | 145.1 | 161.0 | 0.0740 |
| quality, read-ahead 0 | 138.0 | 172.4 | 0.0867 |
| balanced | **89.3** | 99.2 | 0.2011 |
| balanced, rev 38 read-ahead (-pfold) | 99.9 | | |
| balanced without the USB copy | 97.8 | 99.2 | identical to with the copy |

Server rows (decode per token of the last request; the replies differ, ±10%):

| row | ms/token | notes |
|---|---|---|
| balanced | **71.3** (17.5 tok/s) | lowest MemAvailable 1480–1520 MiB |
| balanced without the copy / -pfold | 78.0 / 105.5 | |
| quality / read-ahead 0 | 114.2 / 112.7 | lowest ~1085 MiB |
| quality-exact | 205.6 | |
| fast | 108.2 | still slower than balanced (no substitution routing) |
| Studio's sampling, new / rev 38 top-p | 77.0 / 72.6 | between tokens 11.6 / 12.6 ms (greedy 7.2) |
| long prompt (quality, 32k, ~9,500 tokens) | 134.9; prompts 67 tok/s | lowest 767 MiB, one cache shrink |

Findings:
- **The USB copy plus rev 38.1's read-ahead: −9 to −11% in balanced** (fixed text 97.8 → 89.3 ms), with the same output.
  Rev 38's read-ahead is clearly slower (99.9).
- **Read-ahead 2 in quality with the copy:** KL better (0.087 → 0.074) but 5% slower on the fixed text (138.0 → 145.1);
  without the copy (rev 38.1) it was 7% faster. The disk has less to do with the copy, so wrong guesses cost more than
  they save. Kept for its KL; rev 40 measures read-ahead 1 in between.
- **Top-p:** between tokens 12.6 → 11.6 ms. Studio's sampling still costs ~4.4 ms a token over greedy.
- **Compute buffers are sized per graph, not once.** ggml-alloc reallocates when a graph needs more than it has, and
  keeps the new size. Balanced reserved 1472 MiB of GPU compute buffers for prompts but held 907 MiB at exit (decode
  needs less); the long-prompt row grew to 1592 MiB after its 9,500-token prompt and stayed there. A prompt ubatch
  needs ~0.6 GiB more than a decode step at 32k, more at a longer context (rev 39's context table: ~384 MiB of the
  ~584 MiB each extra 32k costs is prompt scratch). That memory sits unused while decoding: rev 40's experiment.
- **Studio's log** (2026-12-21) was still build 13451 (rev 37: 4 slots, no read-ahead in quality, a 2231 MiB cache at
  64k with 11.7 GiB free). Install the new folder in Studio to get rev 38–40.

Changes:
- **Prompt room (opt-in, `--moe-prompt-room on`, `LLAMA_ARG_MOE_PROMPT_ROOM`).** The elastic cache gets up to 4 GiB of
  extra capacity (sparse buffers: address space only; `FLASHNEXT_PROMPT_ROOM_MAX_MIB` lowers it). After the first decode
  step that follows a prompt, the context frees its compute buffers (new `ggml_backend_sched_release_buffers`, built on
  `ggml_gallocr_release_buffers`); the decode graph allocates only what it needs, and the difference to the prompt
  reserve is the "room". The cache may then grow by the room (the usual rule: while MemAvailable stays above 1152 MiB).
  Before each prompt ubatch the cache gives back what that ubatch needs (n_tokens/n_ubatch of the room) when
  MemAvailable would otherwise fall under the low mark, waiting for the device to be idle first, and the next decode
  frees the buffers again. Off by default until the board measures it: the cost is a shrink before each prompt (the
  experts evicted then must be read again) and one buffer reallocation per request.
- fn-bench.sh rev40 and `scripts/fn-rev40-test.sh`, NemoChonk only (~2.5 h): balanced and quality with and without the
  room, balanced at 64k ± room, quality with read-ahead 1, fast with substitution routing (`--moe-route-bias 1
  --moe-cache-aware 3`), Studio's sampling on the GPU (`-bs`); long prompts at 32k ± room and layer-major with the
  room; 128k context with ~16,000-token prompts ± room (`FN_BENCH_RUNS=1` support); KL of quality, quality-ra1, two
  "quality-lite" candidates (`--moe-dynamic-k 4:8:0.7`, ± `--moe-route-bias 0.5`), balanced and fast-route. A new
  summary lists each row's compute buffers, the room, the cache's start/largest/last size, the shrinks before prompts
  and the lowest MemAvailable.

Sandbox (lavapipe): the release changes nothing in the output (same replies with and without it, at the same cache
capacity); the decode buffers after a release were 0.2 + 1.0 MiB against 199 + 197 MiB reserved; the shrink before a
prompt ubatch fires and the replies stay the same. Room measured on the test NemoChonk: 669 MiB at 32k (ub 2048),
1617 MiB at 128k.

## rev 39 — rev 38.1's board results: read-ahead in every NemoChonk preset, faster top-p (2026-12-20, board results in rev 40)
Rev 38.1 board run (fn-rev381-test-20261220-201520, 102 min, unsloth UD-Q4_K_XL). **The rows ran without the USB copy:**
fn-bench.sh sets `--moe-mirror off` unless a row asks for the copy, and the rev 38.1 rows did not. The server rows'
replies differ from run to run (substitution routing), which moves their speed by ±10%; the KL runs decode the same
2 × 512 tokens every time and are the better comparison.

NemoChonk, server rows (ms a token over the warm-up and two requests):

| row | ms/token | I/O | between layers | between tokens | hit rate | lowest MemAvailable |
|---|---|---|---|---|---|---|
| balanced | 84.1 | 54.0 | 20.5 | 7.2 | 89.6% | 1718 |
| balanced, rev 38 read-ahead (-pfold) | 91.7 | 62.0 | 20.2 | 7.0 | 89.1% | 1624 |
| balanced, no command buffer reuse | 87.2 | 51.6 | 26.6 | 7.2 | 89.5% | 1582 |
| balanced, read-ahead 4 | 98.3 | 67.6 | 21.0 | 7.2 | 87.2% | 1582 |
| balanced, ubatch 1024 | 91.6 | 61.5 | 20.5 | 7.2 | 89.6% | 1579 |
| balanced, Studio sampling / old top-p | 89.3 / 93.6 | | | 13.0 / 12.9 | | |
| quality | 157.6 | 126.6 | 21.3 | 7.2 | 85.1% | 1183 |
| quality, read-ahead 2 / 2 rev 38 / 4 | 143.7 / 145.0 / 163.8 | 111.8 | 22.2 | 7.1 | 86.1% | 1138 |
| quality, ubatch 1024 | 126.6 | 96.6 | 20.4 | 7.1 | 88.5% | 1651 |
| quality-exact / read-ahead 2 | 260.3 / 257.1 | 227.4 / 222.7 | | | 72.7% | 1189 / 1033 |
| fast | 122.1 | 93.2 | 19.4 | 7.2 | | 1610 |
| long prompt (quality-exact, 32k) | 269.9; prompt 52–55 tok/s | | | | | 960 |

NemoChonk, fixed text (2 × 512 tokens one at a time; KL against the exact run):

| run | ms/token | hit rate | KL | same top token |
|---|---|---|---|---|
| exact (router's own experts) | 481.9 | 62.6% | 0 | |
| quality-exact / read-ahead 2 | 317.4 / 310.5 | 66.1% | 0.0350 / 0.0350 (identical) | 91.4% |
| quality / read-ahead 2 | 172.4 / **161.0** | 83.9 / 83.1% | 0.0803 / **0.0733** | 85.7 / 87.5% |
| balanced / read-ahead 4 | 99.2 / 129.5 | 85.6 / 82.2% | 0.199 / 0.183 | 81.0 / 82.0% |

Flash-Next (server rows): balanced 85.8 (-pfold 82.0, -noreuse 83.5), quality 120.4 (read-ahead 2: 130.5), quality-exact
259.1, fast 96.9 ms. KL quality-exact 0.107, quality 0.208, balanced 0.344.

Findings:
- **Read-ahead in quality is a win for NemoChonk:** 6.6% faster on the fixed text and closer to the exact output (KL
  0.080 → 0.073, because a guessed expert is already there and need not be substituted); 98% of what it read was used.
  It stays off for Flash-Next quality (77% used, slower).
- quality-exact with read-ahead: the same output, 2% faster.
- Read-ahead 4 is worse in balanced and quality (59–92% used, the disk is busy with wrong guesses).
- **Rev 38.1's read-ahead** (4 threads in chunks): balanced −8% against rev 38's (84.1 vs 91.7 ms), quality equal. Its
  second half, reading from the USB copy, was not tested (no copy in any row).
- Command buffer reuse: between layers −6 ms (26.6 → 20.5), but the reads overlap less with recording, so the net is
  −3% for NemoChonk and +3% for Flash-Next (as rev 32 found). Kept on (upstream's default).
- ubatch 1024: balanced slower; quality faster in the server rows but its replies differ, so no default change.
- **Studio's sampling costs ~6 ms a token** (between tokens 13.0 vs 7.2 greedy), and rev 38.1's top-p change did not
  help: real NemoChonk logits mostly put 95% of the mass in the first 256 tokens, so the cost is the passes over all
  262,144 tokens, not the full sort.
- `fast` is slower than `balanced` for NemoChonk (122 vs 84 ms; rev 37: 9.4 vs 11.3 tok/s): it has no read-ahead.
- The lowest MemAvailable was 1.6–1.7 GiB in balanced and 1.1–1.2 GiB in quality, 960 MiB with the long prompt.

Changes:
- **NemoChonk: read-ahead 2 in every preset** (quality, quality-exact and fast had none). `--moe-read-ahead 0` restores
  rev 38.1. Flash-Next is unchanged.
- **Top-p in three passes** for large vocabularies: softmax, a histogram of the probability mass over 256 logit buckets
  and the gather of the tokens the cut can reach are fused; only those are sorted. Sandbox CPU with Studio's settings:
  3.6 → 2.0 ms on confident tokens, 18 → 4 ms on flat ones; the kept tokens are identical to the old code in 399 of
  400 random cases (the other differs by one token at a 92k-token cut, float rounding). `LLAMA_TOP_P_FULL_SORT=1`
  restores rev 38's code.
- **fn-rev39-test.sh** (fn-bench.sh rev39, ~2 h): NemoChonk only. The rows read the USB copy when there
  is one, as Studio does. Server rows with a warm-up and 3 timed requests (`FN_BENCH_RUNS`): balanced (also
  `-nomirror` and `-pfold`), quality (also `-ra0`), quality-exact, fast, Studio sampling with the new and old top-p, a long
  prompt. Fixed-text runs for KL and speed: exact, quality-exact, quality (± read-ahead), balanced (`-pfold`,
  `-nomirror`). `FN_PARTS="speed kl"`.
- Not changed: the memory plan (the 1.6 GiB left in balanced falls to 960 MiB with a long prompt), ubatch, command
  buffer reuse.

## rev 38.1 — llama.cpp b13539, NemoChonk-Nano decode speed (2026-12-20, not yet tested on the board)
Rev 38 was not run on the board; rev 38.1 replaces it as the build to test. Its changes go after NemoChonk's decode
time as rev 38's Studio logs split it (unsloth UD-Q4_K_XL, USB copy found):

| preset | ms/token | waiting for the disk | between layers | between tokens | misses/layer | disk MiB/s |
|---|---|---|---|---|---|---|
| balanced (32k) | 95.4 | 57.4 | 26.1 | 10.6 | 0.51 | 899 |
| quality (32k) | 143.8 | 105.4 | 26.6 | 10.4 | 1.10 | 932 |
| quality-exact (32k) | 243.0 | 202.1 | 28.9 | 10.6 | 2.13 | |

Changes:
- **Upstream sync to b13539** (from b13447): Vulkan fused MoE kernels (#33745), command buffer reuse (#34011),
  NemoChonk recurrent rollback (#35206) and built-in MTP (#35052), the split backend-op tests. Our Vulkan replay
  (rev 32) is dropped for upstream's reuse; `--moe-gpu-replay off` now sets `GGML_VK_DISABLE_GRAPH_REPLAY=1`. Upstream
  clears the add-rms partials on the GPU now, so the integrated-GPU problem of rev 32 does not come back: 92% of the
  splits replayed in the sandbox, also with `GGML_VK_TEST_UMA=1`, and the replies are identical with it off.
- **Read-ahead at full disk speed.** In balanced ~88% of NemoChonk's misses come from the read-ahead, but it read
  each expert tensor on one of 2 threads from the main drive only: at most 2 reads in flight (the board's disk test:
  544 MiB/s at queue depth 2, 749 at 4) and none from the USB copy (~230 MiB/s more), while the miss reads use 6
  threads plus 2 on the copy. Now 4 threads share every entry in 256 KiB chunks, and the mirror threads read chunks
  from the copy, leaving the last 2 to the main drive (`FLASHNEXT_PREFETCH_THREADS`, `FLASHNEXT_PREFETCH_MIRROR`,
  `FLASHNEXT_PREFETCH_TAIL`). Same output (sandbox KL identical to the old read-ahead); the copy's share went from
  4% to 17% in the sandbox run. This is also why read-ahead in quality was slower on Flash-Next (rev 30): it moved
  reads from the fast path to the slow one. The test tries it again.
- **Fused down projection + expert sum with substitution routing.** The routed weights were computed between the down
  projection and the weighting, so upstream's MOE_DOWN_SUM kernel never matched in balanced and quality (it did in
  quality-exact). They are now added to the graph first: one kernel instead of 2 + 2·K nodes per MoE layer. KL against
  the unfused run 0.133615 vs 0.133601 (summation order).
- **Top-p over a large vocabulary.** With Studio's NemoChonk settings (top_k 0, top_p 0.95, min_p 0.01, temperature
  0.7) top-p sorted all 262,144 tokens whenever the first 256 held less than 95% of the mass. It now widens 8× at a
  time, and sorts everything at once only when the sorted part holds less than half of p (mass spread thin; widening
  in steps cost more there in the dry run: 74 vs 58 ms between tokens on random weights). Sandbox CPU on synthetic
  logits: uncertain tokens 13.6–19 → 4.7–9.5 ms, confident ones 2.3–3 ms either way, flat ones ~18 ms either way
  (top_k 4096 in front would be ~1–1.5 ms). `LLAMA_TOP_P_FULL_SORT=1` restores the old sort.
- **fn-rev38.1-test.sh** (fn-bench.sh rev381, ~2.5 h; `FN_PARTS="nc fn ink kl"`):
  - NemoChonk: smoke; balanced and quality, each change against the rev 38 way (`-pfold`, `-noreuse`,
    `-studio-oldtopp`); candidates read-ahead in quality (`-ra2`, `-ra4`, `-ra2-pfold`), `balanced-ra4`,
    `--nvme-ubatch 1024`; Studio's sampling (`FN_REQ_STUDIO=1`); quality-exact ± read-ahead (identical replies); a long
    prompt; KL of the presets and candidates;
  - Flash-Next: presets, `balanced-pfold`, `balanced-noreuse`, `quality-ra2`; Inkling at 32k; Flash-Next KL.
- Sandbox regressions (lavapipe): NVMe exact vs regular KL 0 (NemoChonk medium, q35moe medium at ubatch 1); old and
  new read-ahead identical; test-backend-ops SSM_CONV 75/75, MUL_MAT_ID 1723/1723, LIGHTNING_INDEXER 292/292.
- Not done: NemoChonk's built-in MTP needs the converter's separate MTP GGUF, and on Flash-Next MTP drafts were slower
  in NVMe mode (3.3 vs 4.7 tok/s: a step reads the experts of two tokens).

## rev 38 — memory fixes from rev 37's board run and Studio logs (2026-12-20, not yet tested on the board)
Rev 37 on the board (fn-rev37-test-20261218-091308, 110 min):

| row | tok/s | prompt tok/s | notes |
|---|---|---|---|
| ink-32k / ink-128k | 57.8 / 56.5 | 270 | 128k → 75,776 tokens; lowest MemAvailable 1100 / 756 MiB |
| Flash-Next balanced, fast, balanced-replay | killed | | the watchdog stopped them at 688–699 MiB free during the first request |
| quality / quality-exact | 10.3 / 4.7 | 15.8 / 15.3 | lowest 1010 / 939 MiB |
| balanced-warm | 13.2 | 23.8 | one cache shrink, lowest 705 MiB |
| balanced-mirror (USB copy) | 16.0 | 27.9 | 62.5 ms per token |
| quality-exact-mtp2 | 3.3 | | 73% of the drafts accepted, replies identical; slower than without (4.7) |
| studio-quality / -novision | 10.6 / 12.0 | 62 | |
| long-exact / long-exact-lm1 | 5.3 / killed | 59.9 | layer-major went down to 698 MiB free |
| NemoChonk balanced / mirror / fast | 11.3 / 13.0 / 9.4 | 16.6 / 20.3 / 21.3 | AtomicChat MXFP4_MOE; lowest 1600–1700 MiB |
| NemoChonk quality / quality-exact / exact | 6.8 / 3.7 / 2.35 | 11.5 | lowest 2100–2300 MiB |
| NemoChonk long (~9,500 tokens) | 4.3 | 53.6 | long-lm1 killed at 623 MiB |

- **Layer-major KL against token-major: 0** (−0.000011; rev 36: 0.126). The stale-copy fix works. 4-layer windows were
  killed at 448 MiB free.
- **KL against the full model:** quality-exact 0.104, quality 0.206, balanced 0.319 (as on b13358).
- **NemoChonk:** 3 of 3 smoke answers right. KL against the router's own experts: quality-exact 0.035, quality 0.082,
  balanced 0.199. Its layer-major KL run was killed by the perplexity tool's logits (262,144 × 4 bytes a token).
- **The GPU governor was left in performance mode** at the end: a server killed with SIGKILL cannot switch its boost off.

Studio logs (2026-12-18/19, NemoChonk unsloth UD-Q4_K_XL with the USB copy):
- **Studio's NemoChonk launches had 4 server slots.** The server's auto mode opens 4 with a unified KV cache; Flash-Next
  had 1 only because of its vision projector. Each slot kept its own checkpoints and recurrent state (RS buffer 217 MiB
  instead of 54), and Studio's side requests ran in other slots. A 7-hour 64k quality session went down to 398 MiB free,
  and the cache shrank from 2,792 to 1,960 MiB. Decoding: 5.2–7.0 tok/s; a 47k-token prompt went in at 52 tok/s.
- **Short sessions:** quality 32k about 6.6 tok/s (cache 4,245 MiB), balanced 32k about 10 tok/s (3,956 MiB; the
  read-ahead served 87% of the misses, and 91% of what it read was used). Prompts 41–55 tok/s.
- **The expert cache was small** because the launcher counted NemoChonk's KV for all 40 layers (see below), and because
  Studio started with 9.7–12.3 GiB available.

Changes:
- **NemoChonk's KV estimate:** layers with `head_count_kv` 0 have no KV cache. Mainline's GGUFs have no
  `recurrent_layers` key, so all 40 layers were counted instead of 8: 544 MiB too much at 32k, 1.1 GiB at 64k. Sandbox
  plan with the board's memory: 32k 5,949 → 6,237 MiB, 64k 4,565 → 5,653 MiB.
- **One server slot in NVMe mode** when `--parallel` is not given (logged). More slots given with `--parallel` add
  3 × 128 MiB each to the reserve.
- **NVMe reserve +256 MiB** for b13447's larger compute buffers (GPU 1,335 → 1,447 MiB, host 133 → 153 MiB at batch
  2048 and 32k, Flash-Next). Flash-Next's cache is 256 MiB smaller at every preset.
- **Layer-major prompts:** one-layer windows (`FLASHNEXT_LAYER_MAJOR_WIDE=1` keeps N), because a window keeps the
  expert copies of all its layers. While it is on, the reserve is 384 MiB larger: the elastic cache can only shrink
  between decode calls, and one layer-major call takes the whole batch.
- **Expert uploads** go in pieces of at most 64 MiB, and the pinned staging buffer stops doubling at 256 MiB. Before,
  a run of hundreds of consecutive experts (NemoChonk: 3.2 MiB each) could grow it to the whole run. Its growth is now
  logged.
- **fn-rev38-test.sh** (fn-bench.sh rev38, = rev37 with fixes):
  - the GPU governor is switched back after every row and KL run if a killed process left it pinned;
  - NemoChonk's KL runs keep 768 MiB free (1,536 MiB for the layer-major pair) for the perplexity tool's logits;
  - the 4-layer-window KL row is gone.

## rev 37 — llama.cpp b13447, NemoChonk-Nano in NVMe mode, the layer-major fix (2026-12-18, board results in rev 38)
Rev 36 on the board (fn-rev36-test-20261218-000913, 35 min):

| row | ms/token | tok/s | prompt tok/s | notes |
|---|---|---|---|---|
| ink-32k | 17.7 | 56.6 | 273 | regular mode, q8_0 KV, lowest MemAvailable 1600 MiB |
| ink-64k | 17.7 | 56.5 | 273 | lowest MemAvailable 871 MiB |
| ink-128k | 17.7 | 56.4 | 274 | context 72,704 (q8_0), no OOM; lowest MemAvailable 770 MiB |
| studio-quality | 94.9 | 10.5 | 61.9 | vision projector loaded: cache 4,583 MiB |
| studio-quality-novision | 66.2 | 15.1 | 64.5 | `--moe-vision off`: cache 5,791 MiB |
| studio-quality-lm1 | 119.1 | 8.4 | 90.5 | layer-major prompts; cache shrank once to 4,041 MiB |
| balanced (64k) | 63.2 | 15.8 | 23.2 | cache 6,557 MiB (rev 35: 66.4 ms) |

- **Inkling-2-Mini:** no hang and no OOM at any context.
- **Studio's checkpoints:** lowered to 2. The cache did not shrink in the token-major Studio rows (0 shrinks).
- **The vision projector** costs Flash-Next a third of its decode speed: 1.2 GiB less cache, 94.9 against 66.2 ms
  per token. `--moe-vision off` is worth it whenever no images are sent.
- **Layer-major prompts:** 90.5 tok/s against 61.9 on a ~9,500-token prompt (+46%), but:
  - the replies differed from token-major (0 of 2 identical);
  - KL against token-major was 0.126 with the copy skipping, and 0 without it (`FLASHNEXT_LM_SKIP=0`, 99 s against
    41 s).

Changes:
- **Fix, layer-major prompts:** the window graphs skip expert copies that a device copy already holds from the previous
  ubatch's graph. When the compute buffer grew, it was reallocated with the same `ggml_backend_buffer_t` address and
  the same Vulkan base offset, so the skip check passed on a fresh, zeroed buffer. The kept copies are now also keyed
  on the buffer size (ggml-alloc only reallocates to grow). `FLASHNEXT_LM_VERIFY=1` reads back every skipped expert
  and warns if it differs. Sandbox (64-expert test model, 2 MiB cache): KL 0.006–0.036 before, 0 after, for windows of
  1, 2, 3, 4 and 8 layers; qwen35moe 0 for 1 and 3.
- **llama.cpp b13447** (89 commits after b13358). Merged with the new upstream code:
  - the MoE cache: upstream's new features (CPU share within the graph #34267, per-device binding #34911, bank
    dedup for looped layers #33130) give way to this project's cache, as before;
  - upstream's `--moe-cache-fit` (#34318) is kept for regular mode and ignored in NVMe mode (logged), where the
    launcher sizes the cache. On an integrated GPU it counts all host experts against the free memory, so on the BC-250
    it would change nothing;
  - the CPU short conv is a template (F32/BF16) upstream now; the fused residual/taps stay F32;
  - `llama_get_memory_available` and `llama_model_moe_cache_borrow_n_tokens` (0: the cache never borrows the compute
    buffers) are kept for upstream's callers.
- **NemoChonk-Nano-95B-A7B** (Mistral 5 Nano; mainline since b13445, #35028), in NVMe mode:
  - launcher: the recurrent (GDP) layers are out of the KV estimate, the indexer keys are reserved for the attention
    layers only, the experts stay in the file mapping in NVMe mode (MXFP4 would get a 47.9 GB CPU repack buffer);
  - the presets apply. Substitution routing works with the router logits the model passes in. The read-ahead applies
    the next layer's router to that layer's shortcut read of the 3 residual streams. On the test model, 90–96% of the
    decode misses came from the read-ahead. `FLASHNEXT_NC_EXACT=1` keeps the router's own experts;
  - layer-major windows carry the 3 streams;
  - the USB copy works with the two shards (sandbox: 57% of reads from the copy, KL 0);
  - `nemochonk.jinja` (mainline's template, tools and thinking) is copied into the built folder;
  - sandbox: AtomicChat's GGUF layout loads (sparse copy); NVMe = regular mode (KL 0); the presets' methods are active.
- **fn-rev37-test.sh** (fn-bench.sh rev37): one run over everything so far, ~3 h; `FN_PARTS="ink fn long kl nc"`.
  Long quality-exact replies with and without layer-major prompts must now be identical.

## rev 36 — fixes from rev 35's board run and the logs of long Studio sessions (2026-12-17, not yet tested on the board)
From the Studio logs:
- **The expert cache shrank during long chats and never grew back.**
  - In a 21 h quality session it went from 4,636 to 1,644 MiB in 9 shrinks (lowest MemAvailable 396 MiB), and
    generation fell from 6.3 to 3.5 tok/s. Speed followed the cache size; the depth of the context hardly mattered
    (3.56 vs 3.42 tok/s at 8–30k vs 30–70k tokens).
  - Short follow-up prompts (15–23 tokens) took 25–40 s: batches of up to 32 tokens go through the starved cache.
  - Causes:
    - Studio passes `--ctx-checkpoints 9` from its own host budget: 9 × 113 MiB where the launcher counted 2.
    - The vision projector (`--mmproj`, 0.85 GiB weights + 248 MiB encoder buffer) loads after the launcher sized
      the cache.
    - Rev 26's rule lets the cache grow only up to the lowest MemAvailable seen while computing.
- **Studio's quality runs used batch 1024.** Studio passes `-ctk q8_0 -ctv q8_0`; the rule "1024 above 32k unless
  q8_0" only knew the q8_0 the launcher chose itself, so their long prompts ran at 27–35 tok/s.

From rev 35's board run:
- **Inkling-2-Mini at `-c 131072`:** rev 35 gave it 113,664 tokens with a q8_0 KV. The kernel then killed the server
  while it reserved its compute buffers: the decision only compared the GPU side with the device's free memory.
- **Inkling-2-Mini at 32k stopped answering** in its third request. The GPU was at 100% and MemAvailable at
  ~650 MiB, with the prompt cache allowed 1 GiB and 8 checkpoints.
- **Layer-major prompts on Flash-Next:** KL 0.126 against token-major (2 × 1024 tokens, ubatch 256), where the
  sandbox gives 0.

Changes:
- **Checkpoints on shared memory:** at most 2 in both modes, also when `--ctx-checkpoints` is given (logged).
  `FLASHNEXT_CTX_CHECKPOINTS=N` keeps N.
- **The vision projector is counted:** file size + 288 MiB, in NVMe mode's memory sum and in the regular-mode
  decision. The new `--moe-vision off` (`LLAMA_ARG_MOE_VISION`) drops it at argument time; the server sets it up
  before the launcher runs.
- **The prompt batch** follows the KV type in use: 2048 with any q8_0 KV.
- **Regular mode on shared memory also checks the host.** It counts the weights, KV cache, input embeddings, compute
  buffers (192 MiB + context × ubatch × 14 bytes), projector, 2 checkpoints (the window's KV / 128 MiB recurrent
  state), prompt cache and 512 MiB, against MemAvailable.
  - The regular-mode prompt cache is 256 MiB (was 1024).
  - With 14,097 MiB available, Inkling-2-Mini at `-c 131072` gets 76,800 tokens; 32k and 64k are unchanged.
  - Without `-c`, a model whose weights fit no longer falls back to NVMe mode when 32k does not fit.
- **Layer-major windows use the KV sizes each ubatch had when it was applied**, as token-major does.
  - The K/V row lists leave out cells above the ubatch's positions (`llama_kv_rows_slice::p_max`, set while
    windows run).
  - Rev 34 used the final state's sizes, with the later ubatches' cells in view but masked. That fixed rev 34's
    `dst < end` assert, but on the board it gave KL 0.126.
  - Sandbox: identical to token-major on qwen35moe and a random qwen4exp, with and without `-kvu`; the server case of
    rev 34 runs and gives the same text. `FLASHNEXT_LM_SKIP=0` turns off the copy skipping (a check for the board).
- **Test hook:** `FLASHNEXT_TEST_HOST_MIB` (with `FLASHNEXT_TEST_FREE_MIB`).
- **Not changed:** the elastic cache's growth rule. With the checkpoints and the projector counted, the shrinking
  should mostly stop; the rev 36 test shows the elastic line of each row.

`fn-rev36-test.sh` (~50 min) runs:
- Inkling-2-Mini at 32k, 64k and 128k as Studio starts it, plus the kernel log of the last 90 min;
- Flash-Next quality as Studio starts it (q8_0, 9 checkpoints, the projector if found) on a 9,600-token prompt, also
  with `--moe-vision off` and with layer-major prompts;
- balanced;
- the layer-major KL check, also with `FLASHNEXT_LM_SKIP=0`.

### Rev 35 on the board (fn-rev35-test 2026-12-16 22:19, 32 min)

| row | tok/s (first / 2nd / 3rd) | prompt tok/s | cache MiB | hits |
|---|---|---|---|---|
| ink-32k (regular, F16 KV) | 57.08 / 57.13 / failed | 158 / 271 | – | – |
| ink-64k (regular, q8_0 KV) | 56.65 / 56.64 / 56.58 | 196 / 272 / 277 | – | – |
| ink-128k (113,664 tokens) | killed while loading (exit 137) | | | |
| ink-nvme (rev 34's mode) | 10.64 / 22.20 / 23.28 | 20 / 50 / 54 | | |
| balanced (32k) | 8.52 / 15.50 / 14.63 | 14 / 23 / 24 | 6642 | 92.78% |
| balanced-128k | 8.20 / 10.55 / 12.61 | 15 / 19 / 20 | 4249 | 90.13% |
| quality (64k) | 6.91 / 13.50 / 11.83 | 11 / 15 / 17 | 6008 | 91.99% |
| quality-exact | 4.08 / 4.48 / 5.05 | 11 / 15 / 16 | 6034 | 77.46% |
| balanced-mtp2 | 7.54 / 10.91 / 8.50 | 14 / 20 / 20 | 4755 | 80.21% |
| quality-exact-mtp2 | 3.13 / 3.11 / 2.45 | 11 / 13 / 13 | 3860 → 3596 | 59.65% |

- **Inkling-2-Mini:** 57 tok/s in regular mode against 23 in NVMe mode (2.5×). The q8_0 KV at 64k costs nothing
  measurable.
- **Flash-Next on b13358:** ms/token from the TSV, against rev 34 (b13235) run 2:
  - balanced 66.4 (62.5);
  - quality 79.0 (82.5);
  - quality-exact 209.9 (218.1).

  The same speed. KL: quality-exact 0.1036, balanced 0.3275 (rev 34: 0.102 / ~0.33).
- **balanced-128k:** works. The cache was 4,249 vs 6,642 MiB, 86.4 vs 66.4 ms/token (−23% tok/s).
- **MTP head:** it loads now: the draft shares the target's compute buffers and its KV is q8_0, and nothing ran out
  of memory. But it is slower:
  - balanced 103.0 ms/token at 60% acceptance;
  - quality-exact 359.7 at 90% acceptance.

  Replies were identical to quality-exact. The 2.1 GiB it takes from the expert cache costs more than the drafts
  save. It stays off.
- **Layer-major:** KL 0.126 against token-major (see rev 36). 39,924 expert copies, 75,156 skipped.

## rev 35 — Inkling-2 back in regular mode, contexts above 64k, llama.cpp b13358 (2026-12-16, not yet tested on the board)
Fixes:
- **Inkling-2-Mini ran in NVMe mode, at less than half its speed, with the context capped at 32k.**
  - The auto mode's memory estimate counted every layer's KV cache at the full context. Inkling-2-Mini has 48 cache
    slots (24 layers, 12 of them looped 3 times). 40 of them are sliding-window layers that keep 1,024 tokens.
  - So at Studio's 64k it estimated 9.8 GiB of weights + 6 GiB of KV + 1.5 GiB, which is more than the 13.4 GiB free.
    The real KV is 2.2 GiB.
  - Now the estimate reads `sliding_window`, the `sliding_window_pattern` (a bool per layer, or a period) and the loop
    (`loop.start/end/count`). A sliding-window layer counts the window plus a ubatch, rounded to 256.
- **A model whose weights fit but whose KV cache does not** stays in regular mode:
  - with a q8_0 KV cache if that fits (Inkling-2: ≤ 2% slower, rev 3);
  - otherwise with the largest context that fits, and a warning naming it.

  NVMe mode is for models that don't fit at all (`--nvme-mode on` still forces it). Without `-c`, llama.cpp's own
  `--fit` sizes the context as before.
- **Flash-Next ignored a `-c` above its preset's cap** (32k for fast/balanced, 64k for quality).
  - A `-c` above 64k is now honored, up to the model's trained context.
  - The expert cache gives up the room for the extra KV cache and buffers, but not below `FLASHNEXT_MIN_CACHE_MIB`
    (3072). If it would, the context is lowered to the largest that keeps it, with a warning. On the sandbox estimate,
    balanced gets 131072 tokens with a 4.4 GiB cache, and asked for 262144 it gets 176128.
  - Studio's Auto context on unified memory is 65536, so Auto keeps the preset's cap, which the presets were measured
    at. `--nvme-ctx-cap N` still sets the cap explicitly.
- **The MTP head's KV cache** took the target's type before the launcher had switched the target to q8_0, so it came
  out F16 on the board. It is now set afterwards.

llama.cpp b13358 (from b13235, 123 commits). Of note here:
- **Vulkan shaders are compiled when first used**, by a Shaderc that the build fetches from GitHub. glslc is no longer
  needed. The first reply after a start is a few seconds slower.
- **IQ3_S and IQ3_XXS dequantization with `LOAD_VEC_A=8`** (#34104): the quants of the GSQ-RCO models.
- **A draft context shares its target's compute buffers** (#34202). That is about 570 MiB for the Qwen3.8 MTP head,
  which rev 34's board run ran out of.
- **#33473** (the prefill scratch buffers used as extra MoE cache during decode) is reverted by the first patch, since
  this project replaces that cache.
- **#34635** (experts in CPU buffers that are not host memory) is merged. Such layers are not cached by flashnext,
  which reads host experts directly.
- test-backend-ops: the generic GLU tests skip the Inkling-2 loop and depth ops, which are not gated activations. The
  depth-mix ones crashed the Vulkan run.

Checked in the sandbox:
- the patches apply to b13358;
- test-backend-ops on Vulkan (lavapipe) passes: SITU 16, DEPTH_MIX 44, LOOP_CTRL 13, SHORT_CONV 82, SSM_CONV 75,
  L2_NORM 31, SWIGLU/GEGLU 36 each;
- test-llama-archs passes for inkling2, inkling2_loop, qwen35moe and qwen4exp;
- perplexity on the medium qwen35moe test model is identical to rev 34 in both modes (545.7561 NVMe, 549.7235
  regular);
- layer-major prompts are identical to token-major (557.0457);
- the Unsloth Studio end-to-end test passes;
- the mode decisions were checked against the headers of the real Inkling-2-Mini IQ3_S and Flash-Next IQ3_XXS
  GGUFs, with 13,770 MiB free.

`fn-rev35-test.sh` (~50 min) measures Inkling-2-Mini at 32k, 64k and 128k context and in NVMe mode, Flash-Next at
64k and 128k, the MTP head (if installed, without the extra 768 MiB), and the KL checks.

## rev 34 — CPU boost, one wait per layer, warm start, layer-major prompts, MTP head (2026-12-15)
New defaults:
- **One GPU wait per MoE layer** (rev 33 test build). For each MoE layer the copy callback
  read up to four small tensors from the GPU: the selection, the read-ahead prediction, and
  the routing candidates with their weights. On Vulkan, a read into plain memory is a submit
  and a wait of its own, so balanced paid four GPU round trips per layer, about 200 per token.
  - The reads now go into a small pinned buffer and share one wait.
  - The slot map of a layer without misses is uploaded from the same buffer, with a barrier.
  - Output is exactly the same. `FLASHNEXT_AUX=0` restores the old path; the exit log has a
    "pinned readbacks" line.
- **CPU boost** (`--moe-cpu-boost`, on). On the board the `performance` governor made
  decoding 10–14% faster than schedutil (rev 32.1 run below), but it needs root. A
  utilization clamp (`sched_setattr` with `uclamp.min` = 1024) on the main thread, inherited
  by every thread created after it, makes schedutil clock up whenever those threads run, and
  needs no privileges. It needs a kernel with CONFIG_UCLAMP_TASK; otherwise the log says
  "not available".

Experiments (off by default), after [tandem.cpp](https://github.com/ewhacc/tandem.cpp) (ewhacc, MIT):
- **Warm start** (`--moe-warm on|save|off`, default save). The cached experts (layer,
  expert, CRF) are written to `~/.cache/llama.cpp-bc250/<model>.hot` every minute or so of
  decoding and at exit. With `on`, the context reads them back into the cache when it is
  created: the highest CRF first, as many as each group has free slots. On the board the
  first reply after a load ran at about half the speed of the later ones.
- **Layer-major prompts** (`--moe-layer-major N`, layers per window; ported from tandem.cpp's
  `LLAMA_LAYER_MAJOR`). A prompt longer than one ubatch is applied to the memory ubatch by
  ubatch first. Then each window of N layers runs for every ubatch before the next window,
  with the residual stream carried between windows in pinned host memory.
  - With NVMe streaming, a 2048-token ubatch uses nearly every expert of a layer, so a prompt
    of k ubatches read the experts k times. On the board, a 4780-token prompt read about 58
    GB, with 40 GiB of experts in the model.
  - The scheduler now keeps a window's copies of host weights for the whole graph
    (`ggml_backend_sched_set_keep_host_copies`), at the same address from one ubatch to the
    next. The expert copy callback skips experts that are already there.
  - The server hands llama.cpp one logical batch at a time, and the default (2048 tokens) is one
    ubatch, so with layer-major on the logical batch is 4 ubatches (8192 tokens, less with a
    short context). The reserve takes the carried residual stream of those tokens. The server
    still sends a prompt's last ubatch + 4 tokens separately, for its context checkpoints.
  - The windows use the KV sizes of the final state (all ubatches applied). With ubatch i's
    own row count, the server's unified KV overflowed the kv_rows list (an assert, found in
    the sandbox through the server).
  - Memory: `lm_save`/`lm_select` for the KV cache, recurrent, hybrid and hybrid-idx
    contexts.
  - Graph windows: qwen4exp (Flash-Next) and qwen35moe (the sandbox test model).
  - Sandbox: the perplexity is identical. The KL divergence against the token-major run is
    0.000000, with a largest per-token value of 9·10⁻⁶. 71% of the expert copies were
    skipped.
- **MTP drafting with a separate MTP head** (`--moe-mtp auto|FILE`). It finds an MTP-only
  GGUF of the model's architecture in the Hugging Face cache, next to the model, in
  `~/models` or on a USB drive (`<drive>/models`), and sets draft-mtp with it as the draft
  model (2 tokens per step unless `--spec-draft-n-max` says otherwise). The head stays on
  the GPU, all of it except its input embeddings, and its size comes out of the expert
  cache budget. For Qwen3.8 the head is `ewhacc/qwen38-mtp-outq4_K-expsq4_K` (2.5 GiB),
  which tandem.cpp's author made. In the sandbox, drafting runs with a test head;
  acceptance on the real model is for the board.

Scripts:
- `fn-rev34-test.sh` (~2 h, more with an MTP head) runs these rows:
  - CPU boost on and off;
  - old and new readbacks;
  - replay with the new readbacks;
  - warm start (the first reply's speed and the load time);
  - layer-major prompts on a ~9600-token prompt (token-major, 1- and 2-layer windows);
  - MTP rows if a head is found;
  - KL checks: quality-exact with the old and new readbacks must be identical, and
    layer-major against token-major prompts must be ~0.
- `fn-log-summary.sh` shows the CPU boost, warm start, layer-major and draft acceptance lines.

### Rev 34 on the board (fn-rev34-test 2026-12-15 17:09, 30 min)

Speeds are tok/s for the first, second and third reply. The ms per token come from the final "decode per token"
line and include the cold first reply.

| row | tok/s | ms/token | between layers | expert I/O | hits | cache MiB |
|---|---|---|---|---|---|---|
| balanced | 8.52 / 16.22 / 18.57 | 80.9 | 37.1 | 37.0 | 93.56% | 6339 |
| balanced-noboost | 8.27 / 15.56 / 12.68 | 91.0 | 43.0 | 39.4 | 92.99% | 6591 |
| balanced-old (`FLASHNEXT_AUX=0`, no boost) | 7.82 / 14.62 / 14.10 | 92.1 | 43.6 | 38.8 | 93.48% | 6689 |
| balanced-replay | 8.85 / 18.33 / 18.24 | 77.3 | 29.9 | 39.6 | 93.65% | 6696 |
| balanced-warm | 13.99 / 14.57 / 16.75 | 72.0 | 36.2 | 29.2 | 95.70% | 6716 |
| quality | 7.45 / 11.14 / 11.69 | 112.7 | 39.1 | 66.8 | 91.57% | 5791 |
| quality-noboost | 7.02 / 9.66 / 12.48 | 118.0 | 46.3 | 62.6 | 91.94% | 5815 |
| quality-exact | 4.06 / 4.35 / 4.91 | 236.0 | 46.6 | 181.5 | 76.86% | 5835 |

- **CPU boost:** the log shows "CPU boost on (utilization clamp, governor schedutil)".
  - balanced −11% ms per token, quality −4.5%;
  - the time between layers is −14% for balanced and −16% for quality.
  - It stays the default.
- **One wait per MoE layer:** −1% (92.1 → 91.0 ms), with the GPU wait 5.3 → 3.9 ms per token. It stays the default.
- **GPU replay:** 93.7% of graphs replayed.
  - −4.5% on top of the boost (80.9 → 77.3 ms), with the time between layers 37.1 → 29.9.
  - Rev 32.1 measured −3%.
  - It is a candidate default.
- **Warm start:**
  - All 3,988 listed experts (6,640 MiB) were loaded in 15.5 s, at 430 MiB/s; the normal reads run at ~745.
  - Server load took 24.9 s instead of 9.3.
  - First reply 8.52 → 13.99 tok/s, and its prompt 15.0 → 19.1 tok/s.
  - The whole row's decode went 80.9 → 72.0 ms per token, with hits 93.6 → 95.7%.
  - It is a candidate default.
- **Layer-major prompts** (quality, ~9,500-token prompt, 16 tokens generated):
  - prompt speed: token-major 54.98 / 61.03 / 60.96 tok/s, `--moe-layer-major 1` 77.68 / 82.11 / 91.02 (+35 to +49%);
  - each request ran 7,377–7,410 tokens layer-major (4 ubatches) in 64–76 s, of which the carries took 3.3–3.5 s;
  - expert copies: ~63,500 made, ~92,000 skipped;
  - the first and third replies were identical to token-major; the second diverged after a few words (the cache was
    5,515 vs 5,843 MiB because of the carry reserve, and substitution routing depends on the cache);
  - lowest MemAvailable 713 MiB (token-major 944), with one elastic shrink (5,515 → 5,219 MiB).
  - `--moe-layer-major 2`: MemAvailable fell to 628 MiB during the first prompt, and the watchdog stopped the server.
    Two windows keep two layers of expert copies. The row is now opt-in (`FN_LM2=1`).
- **Not run:** the MTP rows (no head installed) and the KL checks.
  - The script exited after the failed lm2 row, because three new `x=$(grep … | …)` summary lines failed under
    `set -euo pipefail` when the log had no match.
  - Fixed. `FN_SKIP_SPEED=1 ./fn-rev34-test.sh` runs only the MTP rows (with a quality-exact reference if needed) and
    the KL checks.

### Rev 34 on the board, second run (fn-rev34-test 2026-12-15 21:20, 44 min, with an MTP head installed)

| row | tok/s first/2nd/3rd | ms/token (TSV, 2nd+3rd) | decode per token (final) | hits |
|---|---|---|---|---|
| balanced | 8.65 / 16.96 / 15.03 | 62.5 | 83.3 | 93.13% |
| balanced-noboost | 8.26 / 15.30 / 12.98 | 70.7 | 90.9 | 92.94% |
| balanced-old | 6.49 / 14.08 / 14.13 | 70.9 | 105.6 | 93.61% |
| balanced-replay | 8.86 / 17.76 / 15.81 | 59.6 | 81.0 | 93.12% |
| balanced-warm | 13.03 / 16.89 / 14.70 | 63.3 | 70.6 | 95.64% |
| quality | 7.39 / 10.57 / 13.67 | 82.5 | 110.3 | 91.87% |
| quality-noboost | 6.95 / 9.61 / 12.12 | 92.0 | 119.6 | 91.86% |
| quality-exact | 2.77 / 4.31 / 4.86 | 218.1 | 275.4 | 76.64% |

- **CPU boost:** −12% (balanced) and −10% (quality) by the TSV; between layers 42.7 → 37.4 and 47.0 → 38.9 ms.
- **Replay:** −5% (62.5 → 59.6), with 93.7% replayed.
- **Warm start:** 3,626 experts (6,037 MiB) loaded in 7.9 s at 762 MiB/s (430 MiB/s in the first run). The server
  load took 16.2 s instead of 8.6, and the first reply went 8.65 → 13.03 tok/s.
- **Layer-major (quality, ~9,500 tokens):** prompt 51.7 / 57.4 / 61.0 → 83.6 / 91.4 / 90.8 tok/s. All three replies
  were identical. The cache was 5,474 vs 5,770 MiB, and the lowest MemAvailable 704 vs 991 MiB.
- **KL:** quality-exact 0.102342 with both readback paths (identical).
- **The layer-major KL check failed:** the watchdog stopped both llama-perplexity runs (609 and 670 MiB free).
  - At -c 3072 -b 3072, perplexity holds 3,072 × 248,320 logits (2.9 GiB), which flashnext's sizing does not know about.
  - The test now uses -c 1024 -b 1024 --nvme-ubatch 256 (4 ubatches, 0.95 GiB of logits), with
    `FLASHNEXT_HOST_RESERVE_MIB=1024` for both runs.
- **The MTP rows failed:** the watchdog stopped all three servers during the first prompt (562–669 MiB free).
  - The draft context took 1,887 MiB of weights, 570 MiB of GPU compute buffer, 133 MiB of host compute buffer and
    80 MiB of KV (F16, not the target's q8_0).
  - Rev 34 counted the weights plus 256 MiB and took 2.27 GiB out of the expert cache (6,569 → 4,299 MiB), which
    left ~450 MiB uncounted.
  - The test now keeps 768 MiB more free for the MTP rows (`FN_MTP_RESERVE_MIB`). Rev 35 will count the draft
    context's buffers and use the target's KV type.

### Rev 32.1 on the board (fn-rev32-test 2026-12-14 22:39, 73 min)
- **GPU replay works:** 93.7% of the server graphs and 98.5% of the KL runs' graphs were
  replayed. quality-exact's replies and KL divergence were identical with and without it.
  - The "between layers" time fell: balanced 43.3 → 35.3 ms, quality 47.4 → 38.0, quality-exact
    59.5 → 42.9.
  - The expert I/O wait grew by almost the same amount: with overlap the disk reads ran
    while the split was recorded, so the recording was hidden behind them.
  - Per token: balanced 73.3 → 70.9 ms, quality 101.5 → 100.2. The KL runs took the same time
    (230 s both). It stays off.
- **CPU governor `performance`:** balanced 73.3 → 62.7 ms (−14%), quality 101.5 → 91.6 ms
  (−10%), quality-exact with the USB copy and replay 205 → 196 ms. Hence the CPU boost
  above.
- **Routing limits, second run.** Neither has a cheap middle point; both stay off.

  | variant | KL | ms per token |
  |---|---|---|
  | quality | 0.197 | 101.5 |
  | protect 2 | 0.193 | 114.7 |
  | cap 0.10 | 0.110 | 201.0 |
  | cap 0.06 | 0.104 | 290.3 |
  | quality-exact | 0.102 | 234.2 |

- **Prompt batch 2048:** 53.6 tok/s against 39.4 at 1024 on a 4780-token prompt.
- **USB copy with quality-exact:** 234 → 206 ms per token, prompts 12.7 → 18.5 tok/s.

## rev 32.1 — GPU replay on integrated GPUs; rev 32 board results (2026-12-14)
- **GPU replay fixed for the BC-250.** On the board, rev 32 replayed 0% of the graphs. Every
  capture was dropped because it contained host-side work. With UMA (an integrated GPU),
  `ggml_vk_buffer_memset_async` clears a host-visible buffer with a CPU memset at submit
  time; every graph does this for the RMS-norm partial sums.
  - A capture now keeps each submit's CPU memsets and staging copies and repeats them
    before replaying it. Only copies back to the host still spoil a capture.
  - A capture whose last nodes record nothing (views) now submits the open context itself.
  - The log line counts why captures were dropped. `GGML_VK_TEST_UMA=1` turns on the UMA
    paths on a non-integrated device (sandbox testing).
  - Sandbox with UMA forced on: 97% of the decode graphs replayed. The KL divergence and
    300-token greedy replies were identical to the runs without it.
  - `fn-replay-test.sh` (~40 min) measures it on the board.
- **Rev 32 on the board** (`fn-rev32-test.sh`, 72 min):
  - **Prompt batch 2048 for quality:** a 4780-token prompt went in at 56.8 tok/s against
    39.3 at 1024 (+45%). The expert cache was 5501–5705 MiB, and MemAvailable never dropped
    below 1049 MiB. Kept.
  - **CPU governor `performance` vs schedutil:** `balanced` 69.4 → 66.1 ms per token,
    `quality` 95.9 → 88.0 ms. "Between layers" fell from 41.9 to 38.0 ms and from 46.8 to
    39.8 ms. Recommended in the README; it needs root, so it is not a default.
  - **Routing limits**, KL divergence (2 × 512 tokens) and ms per token:

    | variant | displaced weight | KL | ms per token |
    |---|---|---|---|
    | quality | 18.8% | 0.178 | 96 |
    | protect 2 | 16.0% | 0.172 | 110 |
    | cap 0.10 | 4.2% | 0.108 | 194 |
    | cap 0.06 | 0.02% | 0.104 | 234 |
    | quality-exact | — | 0.102 | 227 |

    Both KL and speed scale with the displaced weight, so neither limit finds a cheap
    middle. Both stay off. Quality's own KL varied 0.178–0.191 between identical runs,
    because routing follows what is cached at the time.
  - **USB copy with quality-exact:** 21% of the bytes came from the copy, and I/O rose from
    745 to 815–901 MiB/s. Per-token time stayed within run-to-run noise (201–237 ms against
    227). Prompts went from 15 to 18.6 tok/s.
  - **GPU replay:** 0% replayed (see 32.1). Replies and KL divergence were identical with
    the option on and off, as they must be when nothing is replayed.

## rev 32 — quality's prompt batch, routing limits, GPU replay (2026-12-13)
- **quality and quality-exact use prompt batch 2048** (was 1024). The q8_0 KV cache (rev 30)
  freed ~800 MiB at their 64k context. With an F16 KV cache above 32k tokens they keep 1024.
  The memory reserve now grows with the attention mask beyond 2048 × 32k (+128 MiB at
  quality's 64k).
- **Limits for substitution routing**, experimental and off by default:
  - `--moe-route-cap F` displaces at most a share F of a token's kept router weight per
    layer;
  - `--moe-route-protect N` never displaces the router's top N experts.

  Both go between quality (KL 0.188, 120 ms) and quality-exact (0.102, 239 ms).
- **GPU replay**, an experiment, off by default (`--moe-gpu-replay on` or `GGML_VK_REPLAY=1`).
  The Vulkan command buffers of a graph seen before are submitted again instead of being
  recorded again, aimed at the ~27 ms per token of CPU recording between layers. Details in
  [docs/technical.md](docs/technical.md#rev-32-limits-for-substitution-routing-gpu-replay-experimental).
- `scripts/fn-rev32-test.sh` tests every change on the board:
  - prompt batch 2048 against 1024;
  - the cap and the protection (speed, KL);
  - replay on and off (its replies and KL divergence must not change);
  - quality-exact with a USB copy;
  - the CPU governor `performance` against the default.
- `fn-log-summary.sh` also shows the GPU replay line.
- Checked in the sandbox (software Vulkan):
  - with the new options unset, the KL divergence is the same as rev 31;
  - with the replay, 92% of the decode graphs replayed, and the KL divergence and 300-token
    greedy replies were identical to the runs without it.

  Not yet run on the board.

## rev 31 — on llama.cpp b13235 (2026-12-13)
- Rebased onto llama.cpp b13235 (6790357), 45 upstream commits after b13190. The patches
  applied without conflicts. The upstream changes that touch the same files:
  - the scheduler now grows its hash table when a graph needs more room;
  - small changes in the graph, context and Vulkan code.
- Same features and defaults as rev 30.1.
- Checked in the sandbox (software Vulkan):
  - with substitution routing off, the KL divergence of the test model is identical to rev 30
    (0.287934);
  - MTP draft routing leaves the output unchanged;
  - the Unsloth end-to-end test passes;
  - `build.sh` builds from scratch.

  Not yet run on the board.

## rev 30.1 — a faster fit (2026-12-13)
- `fn-pred-fit.py` now does one eigendecomposition per layer for all λ, and counts hits
  vectorized. On the board the rev 30 fit took 2.5 hours. Arch's numpy uses the
  reference BLAS unless `blas-openblas` is installed (`sudo pacman -S blas-openblas`).

## rev 30 — new defaults and a fitted read-ahead (2026-12-13, board-tested)
Board results (fn-rev30-test):

| | ms per token | tok/s | KL to all experts |
|---|---|---|---|
| balanced (B = 1, q8_0 KV) | 89 | 14.3 / 15.5 | 0.329 |
| balanced, B = 0.5 | 109 | 10.8 / 11.4 | 0.294 |
| balanced, no substitutions | 130 | 9.6 / 7.9 | 0.327 |
| balanced, F16 KV | 97 | 12.5 / 13.7 | 0.328 |
| quality (B = 1) | 120 | 10.2 / 11.1 | 0.188 |
| quality-exact | 239 | 4.3 / 4.8 | 0.102 |

- **Kept as defaults:** substitution routing (B = 1) and the q8_0 KV cache. The KV cache
  alone saves 8% per token, with the same KL.
- **The fitted predictor guesses much better but runs no faster:**
  - On held-out tokens, its top 2 guesses were among a layer's 6 best experts 98% of the
    time, against 84% for the next layer's router (prec@10 0.67 → 0.85).
  - Decode was no faster (93 vs 89 ms per token). The disk is the limit: a read-ahead read
    takes ~2.2 ms, and a layer leaves ~0.85 ms to hide it in.
  - It stays off and experimental.
  - Reading ahead in quality made it slower (135 vs 120 ms), so quality keeps read-ahead off.
- **`--nvme-ubatch 4096`** gave no gain on a 4,800-token prompt (73 tok/s either way), so
  the batch stays at 2048.
- **Second drive together with routing** (a second run, with the USB copy plugged in and
  found by `--moe-mirror auto`): the copy served 18–20% of the bytes, with no failed reads.

  | | ms per token | prompt tok/s | disk MiB/s |
  |---|---|---|---|
  | balanced | 93 | 22–24 | 742 |
  | balanced + mirror | 86 | 27–29 | 892 |
  | quality | 117 | 15–16 | 756 |
  | quality + mirror | 108 | 19–20 | 928 |

  Decode is 7–8% faster per token and prompts about 20% faster. Routing had already
  halved the disk misses, so the gain is a bit smaller than in rev 28. `--moe-mirror auto`
  stays the default.

- **Presets.** The rev 29 board run measured these, so they are now defaults:
  - `balanced` routes with `--moe-route-bias 1`: 137 → 98 ms per token, KL 0.321 → 0.345.
  - `quality` routes with `--moe-route-bias 1`: 275 → 128 ms per token, KL 0.100 → 0.195.
  - The new **`quality-exact`** (alias `exact`) is the old quality without substitutions.
  - `fast` is unchanged.
- **q8_0 KV cache** in NVMe mode, unless `-ctk`/`-ctv` are given. Flash attention is
  switched on for it (only if q8_0 blocks divide the head sizes), and the cache estimate
  counts the smaller KV. In rev 29: KL 0.2651
  vs 0.2637, and the expert cache was ~300 MiB bigger. `FLASHNEXT_KV_Q8=0` turns it off.
- **Fitted read-ahead predictor** (experimental, off by default), after
  AIEngineOnSmallUniMem's S15/S17 predictor:
  - `fn-pred-calibrate.sh` runs the model on 40 varied chats, with
    `FLASHNEXT_PRED_DUMP` writing every layer's MoE input. It takes ~25 min and writes a
    ~3 GB dump, deleted afterwards.
  - `fn-pred-fit.py` (numpy) fits per layer P_l = W_{l+1}^T + M, with a ridge
    correction M so that x_l P_l matches the logits layer l+1 computes. It reports
    held-out hit rates and writes `~/.cache/llama.cpp-bc250/<model>.fnpred` (~120 MiB
    F16 for Flash-Next), only if the fit is not worse than the router.
  - `--moe-predictor auto|FILE` uses it in place of the next layer's router for the
    read-ahead. The launcher takes its size off the expert cache.
- `--moe-read-ahead N` (`LLAMA_ARG_MOE_READ_AHEAD`) sets the number of experts read ahead
  per layer. It was only an environment variable before.
- `fn-bench.sh rev30` / `fn-rev30-test.sh` (calibrates first if needed) measure:
  - the presets, plus B = 0.5, without routing, and F16 KV;
  - the predictor, for balanced and for quality with 2 read ahead;
  - the mirror with routing;
  - a ~5000-token prompt with `--nvme-ubatch 4096` (rev 29's 816-token prompt was shorter
    than one batch);
  - the KL divergence of each.
- Lavapipe checks:
  - the presets log their settings;
  - `-ctk f16` keeps F16;
  - the dump → fit → load cycle works, with identical output when no routing reads the
    guesses;
  - on synthetic data with a learnable correction, the fit raised top2-in-top6 from 0.65
    to 0.83.

## rev 29.2 — the second drive finds itself (2026-12-12, not yet tested on the board)
- `--moe-mirror auto` is the new default. At start it looks at the mounted USB drives other
  than the model's, in this order:
  1. `<drive>/models`;
  2. its subfolders, one level down;
  3. the drive's top folder.

  It looks for files with the model's file names and sizes. Each find is checked like an
  explicit folder: content samples, then an O_DIRECT read.
  - `--moe-mirror DIR` still names a folder. `--moe-mirror off` turns the mirror off.
  - `FLASHNEXT_MIRROR_AUTO_ROOTS=dir:dir` treats other folders as drives (a second internal
    drive), skipping the USB check.
- The mirror I/O threads start only when a usable copy was found, so without a USB drive
  nothing changes.
- `fn-bench.sh` turns the mirror off for every row that does not ask for it
  (`LLAMA_ARG_MOE_MIRROR=off`). `fn-rev28-test.sh` finds the copy on a USB drive by itself,
  so `FN_MIRROR` is now optional.
- This is a default the board has not measured yet. It is only active when a copy is
  plugged in. `fn-rev28-test.sh` on the ext4 drive decides whether it stays.

## rev 29.1 — the second drive, fixed (2026-12-12, board-tested: the ext4 mirror run)
- `--moe-mirror` never read the copy when the model came from the Hugging Face cache. That
  cache links `snapshots/<rev>/<name>.gguf` to `blobs/<sha256>`, and rev 28 looked for the
  copy under the blob's name. The board's rev 28 test therefore read 0% from the copy; its
  mirror rows are run-to-run noise.
  - The copy is now looked up by the name the model was opened with, then by the resolved
    name.
- A copy that cannot be opened or read with O_DIRECT is reported, not dropped silently. After
  16 failed reads the copy is switched off, and the exit log counts the failures.
- `fn-bench.sh rev28` prints the share read from the copy for each mirror row and sizes
  linked model files correctly.
- Board disk test (rev 28): the copy reads only 161–235 MiB/s (random 256 KiB). The copy
  check streamed about 185 MiB/s. Both drives at once gave 1.29× the M.2 drive alone.

## rev 29 — substitution routing (2026-12-12, board-tested)
- `--moe-route-bias B` (default 0 = off): substitution cache-aware routing while decoding,
  after [AIEngineOnSmallUniMem](https://github.com/LaRazaDelSol/AIEngineOnSmallUniMem).
  - The router's top 16 candidates score log(weight) + B if they are in the GPU cache or the
    read-ahead, and log(weight) otherwise. The best keep their places.
  - A substitute takes the slot of the uncached expert it displaces, with its own router
    weight. `FLASHNEXT_ROUTE_RENORM=1` scales the weights back to their old sum instead.
  - Works with Dynamic K and with `--moe-cache-aware`, single-token ubatches only.
- `--moe-route-bias-mtp B`: the same in the MTP draft context only (exact output).
- The slot maps have a second half with a weight factor per expert. With B = 0 the output is
  identical to rev 28.
- The exit log reports the share of kept experts replaced and of router weight displaced.
- `fn-rev29-test.sh`:
  - balanced with B = 1 and 2, also without the rank-3 drop;
  - quality with B = 1;
  - q8_0 KV;
  - a long prompt with `--nvme-ubatch 4096`;
  - MTP draft routing, if the GGUF has an MTP head;
  - the KL divergence of each, decoding one sequence at a time.
- Tested here on lavapipe: identical KL to rev 28 with B = 0. On the random-weight test model,
  B = 1 replaced 4.9% of the kept experts and cut misses by 4%; KL 0.288 → 0.309. MTP draft
  routing left the output unchanged.
- On the board (fn-rev29-test), balanced went from 137 to 98 ms per token with B = 1
  (KL 0.321 → 0.345), and quality from 275 to 128 ms (KL 0.100 → 0.195). Rev 30 makes B = 1
  the default for both.

## rev 28 — a second drive (2026-12-12, experimental)
- `--moe-mirror DIR` and `--moe-mirror-threads N` (default 2): copies of the model's GGUF
  files on another drive, read by extra I/O threads at the same time as the main drive.
- Threads take chunks from a shared queue, so the faster drive reads more. The mirror threads
  leave the last chunks of each batch to the main drive (`FLASHNEXT_MIRROR_TAIL`, default 2).
- Each copy is checked before use: size, the first MiB, and 15 samples through the file.
- The server log reports the share of bytes read from the copy.
- `fn-disk-test.py`: O_DIRECT random 256 KiB reads from each drive alone and from both at once.
- `fn-rev28-test.sh`: the disk test, a byte-for-byte compare, and the presets with and
  without the copy.
- Tested here: identical output with and without the copy; a corrupted copy is refused. Not
  measured on the board yet.

## rev 27 — new base, new defaults (2026-12-11)
- Rebased from llama.cpp b13019 to **b13190**. Since b13019, upstream reworked its expert
  cache:
  - lookup and fill inside the graph (CUDA);
  - pipelined direct-I/O uploads;
  - a host weight copy per split.

  These patches keep their own cache, which covers the same ground on Vulkan, and adopt
  the per-split host weight copies.
- New defaults:
  - `--gpu-boost 2000` in NVMe mode;
  - overlap on;
  - elastic cache on, without extra growth.
- `--moe-cache-extra` is marked experimental.
- The project is now split into three patches, with `build.sh`.

## rev 26 — speed under the GPU governor
- `--gpu-boost MHZ`: performance mode from cyan-skillfish-governor while computing.
  - With the governor in charge: balanced 6.95 / 9.24 / 8.13 tok/s with the boost,
    5.41 / 6.82 / 5.74 without.
  - That matches the pinned clock.
- Overlap on by default.

## rev 25 — overlap, speculative decoding in NVMe mode
- `--moe-overlap`: expert reads run while the next GPU submission is recorded.
  - Same output.
  - +4–13% tok/s.
- `--nvme-spec`:
  - MTP drafting through the shared expert cache;
  - n-gram drafts. They measured −25% tok/s on chat text, so they stay off.
- Elastic cache: the over-shrink while the GPU was busy is fixed.

## rev 24 — elastic expert cache
- Expert cache banks as Vulkan sparse-residency buffers. Memory is given back below
  768 MiB free and taken again later.
- No measurable speed cost.
- Same output.

## rev 23 — Dynamic K keeps the full-model weights
- The kept experts are no longer renormalized. KL divergence to all experts dropped for
  every preset:
  - balanced 0.39 → 0.27 without cache-aware routing;
  - quality 0.13 → 0.10.

## rev 22 — balanced uses cache-aware routing
- Balanced skips the 4th to 6th expert when it is not in the cache: 134 ms vs 179 ms per
  token.

## rev 20–21 — expert cache study
- Replaying the routing traces through a cache simulator showed the class-LRU policy is
  within 1% of what is reachable without knowing the future.
- Cache-aware routing was added.
- Renormalizing over the loaded experts (rev 21) was measured worse and reverted.

## rev 16–19 — GPU clock
- Found that the governor holds the GPU near 600 MHz during Flash-Next decode: about 22%
  of each token's time is lost.
- Inkling-2 fused ops: two-op depth mix (+8%), norm fusion, clip fusion.

## rev 12–15 — read-ahead
- Next-layer expert prediction and O_DIRECT read-ahead. It is kept for balanced only.

## rev 1–11 — NVMe mode
- NVMe mode, presets and Dynamic K.
- A staged I/O engine (1.9× upstream's uploads).
- O_DIRECT reads (730 MiB/s vs 537 through the mapping).
- Prompt batches of 2048.
- Shared-memory fixes: the loader releases uploaded pages, and a watchdog was added.
- The Unsloth Studio drop-in.
