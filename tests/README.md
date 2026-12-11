# tests

Development checks run without a BC-250 (lavapipe, Mesa's CPU Vulkan driver):

- `make_medium_qwen35moe.py OUT.gguf`: a random-weight qwen35moe model (8 layers, 128 experts) for NVMe-mode tests;
  `make_medium_qwen35moe_mtp.py` adds an MTP block. Needs the `gguf` Python package from llama.cpp's `gguf-py`.
- `unsloth_e2e.py UNSLOTH_SRC BUILT_FOLDER MODEL.gguf`: loads the built folder through Unsloth Studio's own llama.cpp
  backend (all modes and presets, live speed reporting).

Run the scripts with `GGML_VK_VISIBLE_DEVICES=0` so lavapipe is used.
