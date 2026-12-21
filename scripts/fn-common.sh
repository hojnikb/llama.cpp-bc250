# fn-common.sh - sourced by the fn-*.sh scripts
#
# On the BC-250 the GPU allocates from the same 16 GB as Linux, and that memory does not show up in a
# process's RSS (GTT and pinned host buffers). The kernel's OOM killer therefore cannot see which process
# is the hog: on 2026-12-06 it killed the desktop, on 2026-12-07 the scripts' own shells and then the
# desktop again, while the llama process kept its memory. So:
#  - a watchdog kills this folder's llama processes when MemAvailable drops below FN_MIN_FREE_MIB
#    (default 700), before the kernel has to choose;
#  - the llama processes ask to be the first ones the kernel kills anyway (oom_score_adj 1000);
#  - each run waits until the previous run's GPU memory is really back.

fn_protect() {
    echo 1000 > /proc/self/oom_score_adj 2>/dev/null || true
}

fn_mem_avail_mib() {
    awk '/^MemAvailable:/ { print int($2/1024) }' /proc/meminfo
}

# rev 40.1: where the memory is, one line plus the largest processes (MemAvailable already counts the reclaimable
# page cache; Shmem/tmpfs and the GPU's GTT are not reclaimable)
fn_mem_report() { # prefix
    local p=${1:-}
    awk -v p="$p" '
        { v[$1] = int($2/1024) }
        END {
            printf "%stotal %d, available %d, free %d, page cache %d (shared/tmpfs %d), buffers %d, kernel slab %d reclaimable + %d not, swap used %d of %d MiB\n",
                p, v["MemTotal:"], v["MemAvailable:"], v["MemFree:"], v["Cached:"], v["Shmem:"], v["Buffers:"],
                v["SReclaimable:"], v["SUnreclaim:"], v["SwapTotal:"] - v["SwapFree:"], v["SwapTotal:"]
        }' /proc/meminfo
    local d gtt vram
    d=$(fn_gpu_dir)
    if [ -n "$d" ]; then
        gtt=$(cat "$d/mem_info_gtt_used" 2>/dev/null || true)
        vram=$(cat "$d/mem_info_vram_used" 2>/dev/null || true)
        [ -n "$gtt$vram" ] && echo "${p}GPU: GTT ${gtt:+$((gtt >> 20))} MiB, VRAM carve-out ${vram:+$((vram >> 20))} MiB in use"
    fi
    if [ -r /sys/block/zram0/mm_stat ]; then
        awk -v p="$p" '{ printf "%szram: %d MiB stored in %d MiB\n", p, $1/1048576, $3/1048576 }' /sys/block/zram0/mm_stat
    fi
    echo "${p}largest processes (RSS MiB):"
    ps -eo rss=,comm= --sort=-rss 2>/dev/null | head -5 | awk -v p="$p" '{ printf "%s  %6d  %s\n", p, $1/1024, $2 }'
}

# rev 40.1: FN_DROP_CACHES=1: write back, drop the page cache and the reclaimable slab, compact memory. Needs root:
# runs through sudo -n (never asks for a password; without passwordless sudo it says so and goes on)
fn_drop_caches() {
    local cmd='sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory'
    sync
    if [ "$(id -u)" = 0 ]; then
        sh -c "$cmd" && return 0
    elif command -v sudo > /dev/null && sudo -n true 2> /dev/null; then
        sudo -n sh -c "$cmd" && return 0
    fi
    return 1
}

# wait until MemAvailable stops rising (the driver frees a finished process's buffers a little later), max 30 s
fn_wait_mem() {
    local prev=0 cur i
    for i in $(seq 1 30); do
        cur=$(fn_mem_avail_mib)
        if [ "$i" -gt 2 ] && [ $((cur - prev)) -lt 64 ]; then
            break
        fi
        prev=$cur
        sleep 1
    done
    echo "$cur"
}

# fn_watchdog <folder> <log file>: once per script tree; ends with the script that started it
fn_watchdog() {
    [ -n "${FN_WATCHDOG:-}" ] && return
    export FN_WATCHDOG=1
    local dir=$1 log=$2 owner=$$ min=${FN_MIN_FREE_MIB:-700}
    (
        while kill -0 "$owner" 2>/dev/null; do
            avail=$(fn_mem_avail_mib)
            if [ "$avail" -lt "$min" ]; then
                pids=$(pgrep -f "^$dir/llama-" | tr '\n' ' ')
                if [ -n "$pids" ]; then
                    names=$(ps -o comm= -p $pids 2>/dev/null | tr '\n' ' ')
                    kill -KILL $pids 2>/dev/null
                    echo "$(date +%T) watchdog: $avail MiB available, killed ${names}(pids ${pids% })" >> "$log"
                    sleep 3
                fi
            fi
            sleep 0.5
        done
    ) > /dev/null 2>&1 &
    disown 2>/dev/null || true
}

# GPU clock and load while a benchmark runs (amdgpu sysfs, readable without root)
fn_gpu_dir() {
    local d
    for d in /sys/class/drm/card*/device; do
        [ "$(cat "$d/vendor" 2>/dev/null)" = "0x1002" ] && { echo "$d"; return 0; }
    done
    return 0
}

# fn_gpu_sample OUT: every 0.1 s one line "sclk_mhz busy_pct mem_available_mib" until killed
fn_gpu_sample() {
    local out=$1 d hw mhz busy owner=$$   # $$: the script that started it; the sampler ends with it
    d=$(fn_gpu_dir)
    if [ -z "$d" ]; then
        while kill -0 "$owner" 2>/dev/null; do echo "? ? $(fn_mem_avail_mib)" >> "$out"; sleep 0.1; done
        return 0
    fi
    hw=$(ls -d "$d"/hwmon/hwmon* 2>/dev/null | head -1)
    while kill -0 "$owner" 2>/dev/null; do
        mhz=
        if [ -n "$hw" ] && [ -r "$hw/freq1_input" ]; then
            mhz=$(( $(cat "$hw/freq1_input" 2>/dev/null || echo 0) / 1000000 ))
        fi
        if [ -z "$mhz" ] || [ "$mhz" = 0 ]; then
            mhz=$(sed -n 's/^[0-9]*: *\([0-9]*\)[Mm]hz.*\*.*/\1/p' "$d/pp_dpm_sclk" 2>/dev/null | head -1)
        fi
        busy=$(cat "$d/gpu_busy_percent" 2>/dev/null)
        echo "${mhz:-?} ${busy:-?} $(fn_mem_avail_mib)" >> "$out"
        sleep 0.1
    done
}

# fn_gpu_summary FILE: one line, average/min/max clock and average load of the samples
fn_gpu_summary() {
    [ -s "$1" ] || { echo "GPU clock and memory: no samples"; return 0; }
    awk '$1 ~ /^[0-9]+$/ { n++; s += $1; if (min == "" || $1 < min) min = $1; if ($1 > max) max = $1; if ($1 < 1500) low++ }
         $2 ~ /^[0-9]+$/ { nb++; b += $2 }
         $3 ~ /^[0-9]+$/ { if (mem == "" || $3 < mem) mem = $3 }
         END { if (n) printf "GPU clock during the requests: avg %d MHz (min %d, max %d, %d%% of samples below 1500 MHz), GPU busy avg %d%% (%d samples)",
                     s/n, min, max, 100*low/n, nb ? b/nb : -1, n;
               else printf "GPU clock: not readable from sysfs";
               if (mem != "") printf "; lowest MemAvailable %d MiB", mem;
               printf "\n" }' "$1"
}

# cyan-skillfish-governor (SMU) D-Bus: fix the GPU clock for one benchmark row and give it back afterwards.
# Needs dbus.enabled = true in the governor's config.toml; without it (or without permission) this does nothing.
FN_GOV_ARGS=(com.cyanskillfish.Governor /com/cyanskillfish/Governor com.cyanskillfish.Governor.PerformanceMode)
fn_gpu_fix() { # MHZ -> 0 if the governor took it; prints why not otherwise
    local err
    command -v busctl > /dev/null || { echo "# busctl not found"; return 1; }
    if ! err=$(busctl --system --allow-interactive-authorization=no call "${FN_GOV_ARGS[@]}" SetFixedFrequency u "$1" 2>&1); then
        echo "# busctl SetFixedFrequency $1 failed: $err"
        busctl --system list 2>/dev/null | grep -i cyan | sed 's/^/#   on the system bus: /' || echo "#   no cyan-skillfish service on the system bus"
        return 1
    fi
    sleep 0.5
    local d mhz
    d=$(fn_gpu_dir)
    mhz=$(sed -n 's/^[0-9]*: *\([0-9]*\)[Mm]hz.*\*.*/\1/p' "$d/pp_dpm_sclk" 2>/dev/null | head -1)
    echo "# busctl SetFixedFrequency $1: ok (clock now ${mhz:-?} MHz)"
}
fn_gpu_unfix() {
    command -v busctl > /dev/null || return 0
    busctl --system --allow-interactive-authorization=no set-property "${FN_GOV_ARGS[@]}" Enabled b false > /dev/null 2>&1 || true
}

# rev 26: governor state, and its load target for one row
fn_gov_get() { # PROPERTY -> value (busctl's "b true" / "d 0.8" without the type), empty if not readable
    command -v busctl > /dev/null || return 0
    busctl --system --allow-interactive-authorization=no get-property "${FN_GOV_ARGS[@]}" "$1" 2>/dev/null | cut -d' ' -f2- || true
}
fn_gov_status() { # one line: performance mode, load target, frequency range
    local en lo hi rng
    en=$(fn_gov_get Enabled); lo=$(fn_gov_get LoadTargetMin); hi=$(fn_gov_get LoadTargetMax)
    rng=$(busctl --system --allow-interactive-authorization=no get-property com.cyanskillfish.Governor           /com/cyanskillfish/Governor/Range/Current com.cyanskillfish.Governor.Range min max 2>/dev/null | tr '\n' ' ' || true)
    if [ -z "$en" ]; then
        echo "governor D-Bus not readable (cyan-skillfish-governor with dbus.enabled = true needed for --gpu-boost)"
    else
        echo "performance mode (pinned) ${en}, load target ${lo:-?}..${hi:-?}, range (0 = open) ${rng:-?}"
    fi
}
fn_gov_load_target() { # MIN MAX -> 0 if set; prints the error otherwise
    local err
    if ! err=$(busctl --system --allow-interactive-authorization=no call "${FN_GOV_ARGS[@]}" SetLoadTarget dd "$1" "$2" 2>&1); then
        echo "# busctl SetLoadTarget $1 $2 failed: $err"
        return 1
    fi
}

# fn_find_model GLOB: the first match (first shard of a split model, no projector files) under the usual model folders
# (rev 30.1: always succeeds, also under set -e -o pipefail: a folder without a match made grep fail, and with it
# the whole script, silently)
fn_find_model() {
    (
        set +e +o pipefail
        for d in "$HOME/.cache/huggingface/hub" "$HOME/models" "$HOME/Models" "$HOME/llm" "$HOME/Downloads"; do
            [ -d "$d" ] || continue
            find -L "$d" -maxdepth 8 -type f -iname "$1" ! -iname "*mmproj*" 2>/dev/null |
                grep -vE -- '-0000[2-9]-of-|-000[1-9][0-9]-of-' | sort | head -n 1
        done | head -n 1
    )
    return 0
}

# rev 32: the CPU frequency governor (cpufreq), for rows with "performance". Writing it needs root: sudo -n (no password
# prompt in the middle of a run; fn-rev32-test.sh asks once at its start and keeps sudo's timestamp fresh)
fn_cpu_gov() { # -> governor of cpu0, empty if there is no cpufreq
    cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || true
}
fn_cpu_gov_info() { # one line: driver, governor, the available ones, current/max kHz of cpu0
    local d=/sys/devices/system/cpu/cpu0/cpufreq
    [ -r "$d/scaling_governor" ] || { echo "no cpufreq"; return 0; }
    echo "driver $(cat $d/scaling_driver 2>/dev/null), governor $(cat $d/scaling_governor), available: $(cat $d/scaling_available_governors 2>/dev/null)," \
         "cpu0 $(( $(cat $d/scaling_cur_freq 2>/dev/null || echo 0) / 1000 ))/$(( $(cat $d/cpuinfo_max_freq 2>/dev/null || echo 0) / 1000 )) MHz" \
         "$( [ -r $d/energy_performance_preference ] && echo ", EPP $(cat $d/energy_performance_preference)")"
}
fn_cpu_gov_save() { # -> "cpuN=governor ..." for fn_cpu_gov_restore
    local f c out=
    for f in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor; do
        [ -r "$f" ] || continue
        c=${f#/sys/devices/system/cpu/}; c=${c%%/*}
        out+="$c=$(cat "$f") "
    done
    echo "$out"
}
fn_cpu_gov_set() { # GOVERNOR -> 0 if every CPU took it
    local f rc=0
    grep -qw "$1" /sys/devices/system/cpu/cpu0/cpufreq/scaling_available_governors 2>/dev/null || return 1
    for f in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor; do
        echo "$1" | sudo -n tee "$f" > /dev/null 2>&1 || rc=1
    done
    return $rc
}
fn_cpu_gov_restore() { # "cpuN=governor ..." from fn_cpu_gov_save
    local kv
    for kv in $1; do
        echo "${kv#*=}" | sudo -n tee "/sys/devices/system/cpu/${kv%%=*}/cpufreq/scaling_governor" > /dev/null 2>&1 || true
    done
}
