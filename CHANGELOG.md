# Changelog

[llama.cpp-bc250](https://github.com/hojnikb/llama.cpp-bc250) · [project page](https://hojnikb.github.io/llama.cpp-bc250/)

Each revision was measured on the BC-250 before its changes became defaults. The full
measurements are in [docs/technical.md](docs/technical.md).

## rev 29.2 — the second drive finds itself (2026-12-12)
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

## rev 29.1 — the second drive, fixed (2026-12-12)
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

## rev 29 — substitution routing (2026-12-12, experimental)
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
  routing left the output unchanged. Not measured on the board yet.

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
