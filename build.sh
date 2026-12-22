#!/usr/bin/env bash
# build.sh - fetch llama.cpp, apply the llama.cpp-bc250 patches and build a ready-to-use folder
# https://github.com/hojnikb/llama.cpp-bc250
#
#   ./build.sh                    # the llama.cpp release the patches were tested on (see patches/BASE)
#   ./build.sh --ref latest       # the newest llama.cpp release (the patches may not apply; then use the tested one)
#   ./build.sh --ref b13235       # any tag, branch or commit of llama.cpp
#
# Options:
#   --ref REF        llama.cpp tag/branch/commit, "tested" (default) or "latest" (newest bNNNNN release tag)
#   --src DIR        where llama.cpp is cloned/updated (default: ./llama.cpp)
#   --out DIR        the finished folder: binaries, libraries, benchmark scripts (default: ./dist/llama.cpp-bc250)
#   --jobs N         parallel build jobs (default: number of CPUs)
#   --native         optimize for this machine's CPU (default: x86-64 with AVX2/FMA/F16C, tuned for Zen 2 like the BC-250)
#   --cmake "ARGS"   extra arguments for cmake
#
# Needs: git, cmake >= 3.19, a C++17 compiler, the Vulkan headers and loader, and network access while building:
# since b13358 llama.cpp builds its own Shaderc (shaders are compiled when first used), fetched from GitHub; or pass
# --cmake "-DGGML_VULKAN_SHADERC_SOURCE_DIR=/path/to/shaderc" with a Shaderc checkout populated by utils/git-sync-deps.
#   Arch / CachyOS:  sudo pacman -S --needed git cmake base-devel vulkan-headers vulkan-icd-loader
#   Debian / Ubuntu: sudo apt install git cmake build-essential libvulkan-dev
#   Fedora:          sudo dnf install git cmake gcc-c++ vulkan-headers vulkan-loader-devel
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
repo_url=${LLAMA_CPP_URL:-https://github.com/ggml-org/llama.cpp}
ref=tested
src=$PWD/llama.cpp
out=$PWD/dist/llama.cpp-bc250
jobs=$(nproc 2>/dev/null || echo 4)
native=0
extra_cmake=""

while [ $# -gt 0 ]; do
    case "$1" in
        --ref)    ref=$2; shift 2 ;;
        --src)    src=$(realpath -m "$2"); shift 2 ;;
        --out)    out=$(realpath -m "$2"); shift 2 ;;
        --jobs)   jobs=$2; shift 2 ;;
        --native) native=1; shift ;;
        --cmake)  extra_cmake=$2; shift 2 ;;
        -h|--help) sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
    esac
done

say()  { printf '\n== %s\n' "$*"; }
fail() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

# ---- tools
missing=()
for t in git cmake c++; do command -v "$t" > /dev/null || missing+=("$t"); done
[ ${#missing[@]} -eq 0 ] || fail "missing: ${missing[*]} (see the package lists at the top of this script)"
cmake_ver=$(cmake --version | sed -n 's/^cmake version \([0-9]*\.[0-9]*\).*/\1/p')
if ! printf '3.19\n%s\n' "$cmake_ver" | sort -V -C; then fail "cmake $cmake_ver is too old, 3.19 or newer is needed"; fi

read -r tested_tag tested_commit < "$here/patches/BASE"
case "$ref" in
    tested) ref=$tested_tag ;;
    latest)
        ref=$(git ls-remote --tags "$repo_url" 'refs/tags/b*' | sed -n 's#.*refs/tags/b\([0-9][0-9]*\)$#\1#p' | sort -n | tail -n 1)
        [ -n "$ref" ] || fail "could not list the llama.cpp release tags"
        ref=b$ref ;;
esac
echo "llama.cpp-bc250 $(cat "$here/VERSION" 2>/dev/null || echo dev): llama.cpp $ref (patches tested on $tested_tag)"

# ---- llama.cpp sources
if [ -d "$src/.git" ]; then
    say "updating $src"
    git -C "$src" fetch --tags --force origin
else
    say "cloning $repo_url into $src"
    git clone --filter=blob:none "$repo_url" "$src"
fi
git -C "$src" rev-parse --verify --quiet "$ref^{commit}" > /dev/null || git -C "$src" fetch origin "$ref" ||
    fail "llama.cpp has no ref $ref"
commit=$(git -C "$src" rev-parse --verify "$ref^{commit}")
if [ -n "$(git -C "$src" status --porcelain --untracked-files=no)" ]; then
    fail "$src has local changes; commit or discard them, or use --src with another folder"
fi
git -C "$src" -c advice.detachedHead=false checkout --quiet -B llama.cpp-bc250 "$commit"

# ---- patches
say "applying the patches"
gitid=(-c user.name=llama.cpp-bc250 -c user.email=llama.cpp-bc250@users.noreply.github.com)
if ! git -C "$src" "${gitid[@]}" am --3way --quiet "$here"/patches/0*.patch; then
    git -C "$src" am --abort > /dev/null 2>&1 || true
    git -C "$src" checkout --quiet -B llama.cpp-bc250 "$commit"
    if [ "$ref" != "$tested_tag" ]; then
        fail "the patches do not apply to llama.cpp $ref. Build the tested release instead: ./build.sh (llama.cpp $tested_tag)"
    fi
    fail "the patches do not apply to llama.cpp $ref"
fi
git -C "$src" --no-pager log --oneline "$commit"..HEAD

# ---- build
if [ $native = 1 ]; then
    cpu_flags=(-DGGML_NATIVE=ON)
else
    cpu_flags=(-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON
               -DCMAKE_C_FLAGS=-mtune=znver2 -DCMAKE_CXX_FLAGS=-mtune=znver2)
fi
build=$src/build-bc250
say "configuring ($build)"
# shellcheck disable=SC2086
cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON "${cpu_flags[@]}" \
    -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF \
    -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON \
    -DLLAMA_BUILD_NUMBER="${ref#b}" -DLLAMA_BUILD_COMMIT="$(git -C "$src" rev-parse --short "$commit")-bc250" \
    $extra_cmake
say "building with $jobs jobs (Shaderc, SPIRV-Tools and glslang take a while)"
cmake --build "$build" -j "$jobs" --target llama-server llama-cli llama-bench llama-perplexity llama-fn-dump

# ---- the finished folder
say "assembling $out"
rm -rf "$out"
mkdir -p "$out"
for f in llama-server llama-cli llama-bench llama-perplexity llama-fn-dump; do
    cp -a "$build/bin/$f" "$out/"
done
cp -a "$build"/bin/lib*.so* "$out/" 2>/dev/null || true
cp -a "$here"/scripts/* "$out/"
# NemoChonk: the template with tools and thinking (AtomicChat's GGUF carries a text-only one)
cp -a "$src/models/templates/mistralai-NemoChonk.jinja" "$out/nemochonk.jinja" 2>/dev/null || true
cp -a "$here/README.md" "$out/README.md"
cp -a "$here/docs/technical.md" "$out/TECHNICAL.md" 2>/dev/null || true
{
    echo "llama.cpp-bc250 $(cat "$here/VERSION" 2>/dev/null || echo dev)"
    echo "llama.cpp $ref ($commit)"
    echo "built $(date -u +%Y-%m-%dT%H:%MZ) on $(uname -n)"
} > "$out/BUILD-INFO"

# a quick check that the binaries start and see a Vulkan device
LD_LIBRARY_PATH="$out" "$out/llama-server" --version 2>&1 | head -n 2 || true
LD_LIBRARY_PATH="$out" "$out/llama-cli" --list-devices 2>/dev/null | head -n 4 || true

say "done: $out"
echo "Point Unsloth Studio's custom llama.cpp folder at it, or run $out/llama-server -m MODEL.gguf directly."
