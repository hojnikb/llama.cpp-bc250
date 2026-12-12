#!/usr/bin/env bash
# fn-rev28-test.sh - does a second drive help? (rev 28, --moe-mirror)
#
#   ./fn-rev28-test.sh                                # rev 29.2: finds the copy on a USB drive (<drive>/models)
#   FN_MIRROR=/mnt/usb/flash-next ./fn-rev28-test.sh  # or names its folder
#
# FN_MIRROR is a folder on the second drive (e.g. an NVMe SSD in a USB 3 enclosure) holding copies of the model's GGUF
# files under the same names:
#   cp /path/to/Qwen3.8-Flash-Next-*-of-*.gguf /mnt/usb/flash-next/
# The test (~50 min plus the copy check, governor in charge, do not pin), through fn-cache-test.sh:
#  1. disk test: random 256 KiB O_DIRECT reads from the M.2 drive alone, the second drive alone, and both at once
#     (fn-disk-test.py); the verdict line says whether the two add up
#  2. compares every byte of the copy with the model (FN_MIRROR_VERIFY=0 skips it; ~2-4 min for 70 GiB)
#  3. balanced (also with 4 mirror threads), quality-aware4, quality and a long prompt, each without and with the copy
#  4. KL divergence without and with the copy: the values must be identical
# Without FN_MIRROR it runs the disk test on the M.2 drive and the rows without the copy.
# Close the browser and other big programs first.
here=$(cd "$(dirname "$0")" && pwd)
if [ -n "${FN_MIRROR:-}" ] && [ ! -d "$FN_MIRROR" ]; then
    echo "FN_MIRROR=$FN_MIRROR is not a folder" >&2; exit 2
fi
FN_BENCH_MODE=rev28 exec "$here/fn-cache-test.sh" "$@"
