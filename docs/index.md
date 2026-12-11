---
layout: default
title: llama.cpp-bc250
---

Patches for [llama.cpp](https://github.com/ggml-org/llama.cpp) that make the **AMD BC-250**
(a mining board built around a cut-down PlayStation 5 APU: RDNA1 gfx1013 GPU, 6-core
Zen 2, 16 GB of memory shared by CPU and GPU) run big Mixture-of-Experts models that do not fit in its memory, and run some
smaller models faster.

The main target is **Qwen3.8 Flash-Next** (qwen4exp, 125B parameters, 512 experts per
layer; the IQ3_XXS GGUF is 70 GiB). Its routed experts stay in the GGUF on the NVMe drive
and stream through a GPU expert cache, while everything else runs on the GPU. The same
works for other MoE models of the Qwen 3.5–4 family.

The build drops into **Unsloth Studio** as its custom llama.cpp folder, and it is a normal
llama.cpp otherwise: models that fit run exactly as upstream runs them.

## Results on the board

Qwen3.8 Flash-Next IQ3_XXS on one BC-250 (Vulkan, RADV Mesa 26.3, NVMe), decode speed in
tokens per second for three 128-token chat replies, with the GPU governor in charge:

| preset | tok/s | KL divergence to all experts |
|---|---|---|
| `fast` (3 experts per token) | 7.0 / 11.3 / 9.9 | 0.47 |
| `balanced` (default) | 6.9 / 9.2 / 8.1 | 0.31 |
| `quality --moe-cache-aware 4` | 6.2 / 6.8 / 7.5 | 0.18 |
| `quality` (4–8 experts per token) | 3.3 / 3.5 / 3.9 | 0.10 |

Prompts run at 15–24 tok/s for short chats and up to ~70 tok/s for long ones. Before these
patches, upstream llama.cpp's own expert uploads gave 1.5–2.4 tok/s on the same board.
The `fast` and `quality` rows were measured with the clock pinned at 2000 MHz (rev 23).
The rest were measured under the governor with `--gpu-boost`, which gets the same speed
as the pinned clock (rev 26).

The patches also add fused Vulkan ops for Inkling-2-Mini: 61 tok/s decode, of which the
fused depth mix alone gives +8%. Qwen3.8-27B runs at stock speed (~23 tok/s). Both were
measured on revisions built on b13019.

## Quick start

```sh
git clone https://github.com/<you>/llama.cpp-bc250
cd llama.cpp-bc250
./build.sh                      # clones llama.cpp b13190, applies the patches, builds
```

The finished folder is `dist/llama.cpp-bc250`: the llama.cpp binaries and libraries, plus
the benchmark scripts. `./build.sh --ref latest` tries the newest llama.cpp release.
`./build.sh --help` lists the other options.

Build requirements:

| distribution | packages |
|---|---|
| Arch / CachyOS | `git cmake base-devel vulkan-headers vulkan-icd-loader shaderc spirv-headers` |
| Debian / Ubuntu 24.04+ | `git cmake build-essential libvulkan-dev glslc spirv-headers` |
| Fedora | `git cmake gcc-c++ vulkan-headers vulkan-loader-devel glslc spirv-headers-devel` |

### Unsloth Studio

Point Studio → Settings → llama.cpp → custom folder at `dist/llama.cpp-bc250`, or set
`UNSLOTH_LLAMA_CPP_PATH`. Load the model as usual. A MoE model that does not fit switches
to NVMe mode with the `balanced` preset by itself.

To pick another preset, add it to the model's extra llama-server arguments, with each
flag and each value as a separate entry: `--moe-preset` `fast`. You can also set it as an
environment variable: `LLAMA_ARG_MOE_PRESET=quality`.

### Without Studio

```sh
cd dist/llama.cpp-bc250
./llama-server -m ~/models/Qwen3.8-Flash-Next-IQ3_XXS-00001-of-00002.gguf --moe-preset balanced
```

## What the patches add

- **NVMe mode** (`--nvme-mode auto|on|off`). This mode starts by itself for a MoE model
  whose experts do not fit:
  - every layer runs on the GPU;
  - the routed experts are read from the GGUF with `O_DIRECT` into a GPU expert cache;
  - the cache is sized from the memory that is free.
- **Presets** `fast`, `balanced` and `quality` (`--moe-preset`):
  - **Dynamic K:** the experts per token are cut once their router weight reaches a share
    of the model's top-K weight.
  - **Cache-aware routing:** the 4th and later experts are skipped if they are not
    already in the cache.
  - **Caps:** each preset sets a context cap and a thinking cap.
- **I/O engine:**
  - staged uploads through pinned memory;
  - read-ahead of the next layer's predicted experts;
  - the next GPU submission is recorded while the expert reads run.
- **Elastic expert cache:** the cache gives memory back when MemAvailable runs low and
  takes it again later. It uses Vulkan sparse buffers, so the GPU and the system can
  share the 16 GB without running out of memory.
- **GPU clock boost:** while the model computes, the build asks
  [cyan-skillfish-governor](https://github.com/filippor/cyan-skillfish-governor) for its
  performance mode over D-Bus, and hands the clock back between requests.
  - Flash-Next keeps the GPU busy only about 13% of a token. Without the boost, the
    governor holds it near 600 MHz, and decoding is about 25% slower.
  - The governor needs `dbus.enabled = true`. Without the governor, the boost stays off.
- **MTP drafting in NVMe mode** (`--nvme-spec --spec-type draft-mtp`), for GGUFs that
  have an MTP head, such as Qwen4-35B-A3B.
- **Inkling-2 fused ops:** depth-mix scores and apply, the SITU GLU, the short
  convolution and the l2-norm clip, as single Vulkan ops.

Every option, its default and the measurements behind it are in
[docs/technical.md](technical.md). The history is in [CHANGELOG.md](https://github.com/<you>/llama.cpp-bc250/blob/main/CHANGELOG.md).

## Applying the patches yourself

```sh
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout b13190                         # the release in patches/BASE
git am /path/to/llama.cpp-bc250/patches/*.patch
cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
```

The three patches:
1. **ggml:** the Vulkan backend and the scheduler.
2. **llama:** the expert cache, the graph and the models.
3. **common/tools:** the launcher and the options.

Apply them together. They are made for Vulkan. On CUDA they replace upstream's in-graph
expert-cache lookup with this project's cache, so CUDA users should stay on upstream.

## Measuring

`scripts/` holds the benchmarks used to make every default a measured one; they are
copied into the built folder:

- `fn-rev27-test.sh` is the current regression test, about 45 minutes. It packs its
  results into one archive.
- `fn-all.sh` covers Inkling-2-Mini, Flash-Next and Qwen3.8-27B.
- `fn-bench.sh` holds the individual modes.

## Status

This project is built and tested on one board: a BC-250, CachyOS, RADV Mesa 26.3 and
cyan-skillfish-governor. Changes are made only after a board measurement shows a win.

These are not official llama.cpp or AMD releases.

## License

MIT, the same as llama.cpp. See [LICENSE](https://github.com/<you>/llama.cpp-bc250/blob/main/LICENSE).
