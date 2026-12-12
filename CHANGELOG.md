# Changelog

[llama.cpp-bc250](https://github.com/hojnikb/llama.cpp-bc250) · [project page](https://hojnikb.github.io/llama.cpp-bc250/)

Each revision was measured on the BC-250 before its changes became defaults. The full
measurements are in [docs/technical.md](docs/technical.md).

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
