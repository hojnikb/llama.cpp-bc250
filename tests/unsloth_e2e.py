"""Drive Unsloth Studio's llama.cpp backend against the flashnext drop-in folder.

    python unsloth_e2e_fn.py UNSLOTH_REPO DROPIN_DIR TINY_QWEN35MOE.gguf

The tiny model fits in memory, so `--nvme-mode auto` keeps it in regular mode;
`--nvme-mode on` (passed the way Studio passes a model's extra llama-server
arguments) forces the NVMe path with a preset.  Any Vulkan device works
(Mesa llvmpipe with GGML_VK_VISIBLE_DEVICES=0).
"""
import os
import sys
import tempfile
import time
from pathlib import Path

unsloth_repo, dropin, tiny = (Path(a).resolve() for a in sys.argv[1:4])
home = Path(tempfile.mkdtemp(prefix="fn-unsloth-home-"))
os.environ["HOME"] = str(home)
os.environ["UNSLOTH_LLAMA_CPP_PATH"] = str(dropin)
os.environ.pop("LLAMA_SERVER_PATH", None)
sys.path.insert(0, str(unsloth_repo / "studio" / "backend"))

from core.inference import llama_cpp as lc  # noqa: E402
from core.inference.llama_server_args import validate_extra_args  # noqa: E402

failures = []


def check(cond, what):
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        failures.append(what)


B = lc.LlamaCppBackend
binary = B._find_llama_server_binary()
check(binary == str(dropin / "llama-server"), f"Unsloth found the fork's llama-server ({binary})")
bn = B.probe_build_number(binary)
check(bn is not None and bn >= 13019, f"build number {bn} from --version")
caps = B.probe_server_capabilities(binary)
check(caps.get("help_probe_ok") is True, "--help parsed")
devices = B._run_list_devices(binary)
check(bool(devices), f"--list-devices ({devices})")

for args in (["--nvme-mode", "on", "--moe-preset", "fast"],
             ["--moe-preset", "quality", "--moe-dynamic-k", "3:6:0.7", "--moe-io-threads", "-1"],
             ["--nvme-mode", "off"]):
    try:
        out = validate_extra_args(args)
        check(out == args, f"Studio accepts extra args {' '.join(args)}")
    except ValueError as exc:
        check(False, f"Studio accepts extra args {' '.join(args)}: {exc}")


def run(extra, expect, label):
    backend = B()
    intent = lc.GgufLoadIntent(model_identifier="local/Qwen3.8-Flash-Next-tiny",
                               gguf_path=str(tiny), n_ctx=4096,
                               extra_args=tuple(extra) if extra else None)
    t0 = time.time()
    ok = backend.load_model(intent)
    check(ok and backend.is_loaded, f"[{label}] load_model ({time.time() - t0:.1f}s)")
    if not ok:
        print("\n".join(getattr(backend, "_stdout_lines", [])[-40:]))
        return
    log = "\n".join(backend._stdout_lines)
    for e in expect:
        check(e in log, f"[{label}] log has {e!r}")
    for line in backend._stdout_lines:
        if "flashnext" in line:
            print("   ", line.strip()[:200])

    events = []
    for ev in backend.generate_chat_completion(
            [{"role": "user", "content": "hello"}], max_tokens=24, enable_thinking=False,
            perf_callback=lambda d: events.append(d)):
        events.append(ev)
    texts = [e for e in events if isinstance(e, str)]
    check(bool(texts and texts[-1]), f"[{label}] streamed tokens")
    samples = [e for e in events if isinstance(e, dict) and "type" not in e]
    check(any("prompt_progress" in s for s in samples), f"[{label}] live prefill progress reached Unsloth")
    check(any((s.get("predicted_per_second") or 0) > 0 for s in samples), f"[{label}] live decode tok/s reached Unsloth")
    meta = next((e for e in events if isinstance(e, dict) and e.get("type") == "metadata"), {})
    check((meta.get("timings") or {}).get("predicted_per_second", 0) > 0, f"[{label}] final tok/s in metadata")
    check(backend.unload_model(), f"[{label}] unload_model")
    time.sleep(0.5)


run(None, ["flashnext: regular mode"], "default (auto, model fits)")
run(["--nvme-mode", "on", "--moe-preset", "fast"],
    ["flashnext: NVMe mode", "preset fast", "dynamic K = 3..3", "llama_moe_cache: flashnext I/O"], "nvme fast")
run(["--nvme-mode", "on", "--moe-preset", "quality"],
    ["flashnext: NVMe mode", "preset quality", "dynamic K = 4..8"], "nvme quality")
run(["--nvme-mode", "on"], ["flashnext: NVMe mode", "preset balanced", "dynamic K = 3..6"], "nvme default preset")
run(["--nvme-mode", "off", "--moe-dynamic-k", "3:6:0.6"], ["dynamic K = 3..6"], "regular + dynamic K")

print()
print("FAILED: " + "; ".join(failures) if failures else "ALL PASSED")
sys.exit(1 if failures else 0)
