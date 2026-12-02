#!/bin/sh
# run.sh [OUT_DIR]: runs every K3 probe of this bundle on both core types, as any user, and packs the outputs into
# OUT_DIR.tar.gz (default OUT_DIR: k3-probes-<hostname>-<UTC time> beside this script). Needs no compiler and no root:
# the programs are static (build.sh), the AI cores are reached through ai_exec (/proc/set_ai_thread), and all files
# are written under OUT_DIR. TMPDIR, if set, must be writable; nothing is written to /tmp otherwise.
#
# For each core type (the general-purpose cores, and the AI cores the vendor kernel gives a moved process) the
# measured CPU is the last of the type's first second-level cache group (sysfs); its siblings for vshare_probe are
# the first CPU of the same group, the first of the type's next group and, on the AI cores, the CPU sharing its
# local-memory block (/dev/tcm's own record). Outputs, one file each:
#   identity.txt                  identity.sh, and each type's VLEN (from vxfer_probe)
#   vload-states-{4k,64k}-T.txt   line states against lines evicted from the first level (vload_probe)
#   vload-tcm-T.txt               every local-memory block against base pages, lines evicted
#   vload-tcm-own-T.txt           the measured CPU's own block in each state
#   vload-pages-T.txt             huge pages against base pages over 1 MiB
#   vxfer-T.txt                   scalar/vector transfer and load latency chains (vxfer_probe)
#   vshare-T.txt                  sibling pairs and thread counts (vshare_probe)
#   rvv-bench-T.html              rvv-bench's tables for the load, store and arithmetic instructions compared
#   wall.txt                      seconds each step took
{ # read whole before any of it runs
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/k3-probes-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$out"
taskset=$(command -v taskset)
# Policies, stated here because the probes take none by default. vload_probe: a state or memory that moves a loop's
# median by under 10 % does not change which way to load. vshare_probe: a sibling costing under 5 % of a thread's
# throughput does not change whether another thread pays; 0.1 s windows keep a configuration's least and greatest
# samples within 1 % of each other on the board this was written on.
load_effect=0.1
share_effect=0.05
share_window=0.1
only='vle32.v v8,(t0)|vse32.v v8,(t0)|vle64.v v8,(t0)|vlse32.v v8,(t2),t3|vlse32.v v8,(t2),x0|vlseg2e32.v v8,(t0)'
only="$only|vsseg2e32.v v8,(t0)|vrgather.vv v8,v16,v24|vfmacc.vv v8,v16,v24|vslideup.vx v8,v16,t0"

expand() { # expand LIST: a CPU list (0-3,8) as one CPU a line
  echo "$1" | tr ',' '\n' | while IFS=- read -r lo hi; do seq "$lo" "${hi:-$lo}"; done
}
l2_group() { # l2_group CPU: the CPUs sharing CPU's second-level cache
  for i in /sys/devices/system/cpu/cpu"$1"/cache/index*; do
    [ "$(cat "$i/level")" = 2 ] && { cat "$i/shared_cpu_list"; return; }
  done
  echo "$1"
}
on() { # on TYPE CPU_LIST PROGRAM ARG...: PROGRAM on those CPUs of TYPE (sh has no locals: names kept apart)
  on_type=$1 on_cpus=$2
  shift 2
  if [ "$on_type" = ai ]; then "$here/ai_exec" "$taskset" -c "$on_cpus" "$@"; else "$taskset" -c "$on_cpus" "$@"; fi
}
step() { # step NAME COMMAND...: runs COMMAND, notes its wall time under NAME
  step_name=$1 step_start=$(date +%s)
  shift
  step_status=0
  "$@" || step_status=$?
  echo "$step_name $(($(date +%s) - step_start)) s exit $step_status" >> "$out/wall.txt"
  return "$step_status"
}
start=$(date +%s)
: > "$out/wall.txt"
sh "$here/identity.sh" > "$out/identity.txt" 2>&1

all=$(expand "$(cat /sys/devices/system/cpu/online)")
ai_list=$("$here/ai_exec" /bin/sh -c "$taskset -pc \$\$" 2>/dev/null | sed 's/.*: //') || ai_list=
ai=$( [ -n "$ai_list" ] && expand "$ai_list" || true)
general=$(for c in $all; do echo "$ai" | grep -qx "$c" || echo "$c"; done)
echo "core types: general $(echo $general) ai $(echo $ai)" >> "$out/identity.txt"

for type in general ai; do
  cpus=$( [ "$type" = ai ] && echo "$ai" || echo "$general")
  [ -n "$cpus" ] || continue
  list=$(echo $cpus | tr ' ' ',')
  first=$(echo "$cpus" | head -1)
  group=$(expand "$(l2_group "$first")")
  measured=$(echo "$group" | tail -1)
  same_l2=$(echo "$group" | head -1)
  other_l2=$(for c in $cpus; do echo "$group" | grep -qx "$c" || echo "$c"; done | head -1)
  on "$type" "$measured" "$here/vxfer_probe" > "$out/vxfer-$type.txt" 2>&1 || true
  echo "$type vlenb $(sed -n 's/.*vlenb \([0-9]*\).*/\1/p' "$out/vxfer-$type.txt" | head -1)" >> "$out/identity.txt"

  states="base/evicted base/scalar-read base/scalar-dirty base/clean base/flush base/vector-read base/vector-dirty"
  for footprint in 4096 65536; do
    step "vload-states-$footprint-$type" on "$type" "$measured" "$here/vload_probe" "$load_effect" "$footprint" \
      $states > "$out/vload-states-$((footprint / 1024))k-$type.txt" 2>&1 || true
  done
  step "vload-pages-$type" on "$type" "$measured" "$here/vload_probe" "$load_effect" 1048576 base/evicted \
    huge/evicted > "$out/vload-pages-$type.txt" 2>&1 || true

  # Local memory: every block from the AI cores, block 0 alone from the others (one block shows the path).
  partner=
  blocks=$(grep -c '^local memory: /dev/tcm block' "$out/vload-states-64k-$type.txt" || true)
  if [ "$blocks" -gt 0 ]; then
    own=0 arms=
    for b in $(seq 0 $((blocks - 1))); do
      mask=$(sed -n "s/^local memory: \/dev\/tcm block $b .* cpus \(0x[0-9a-f]*\)$/\1/p" \
        "$out/vload-states-64k-$type.txt")
      if [ $((mask >> measured & 1)) = 1 ]; then
        own=$b
        for c in $cpus; do [ "$c" != "$measured" ] && [ $((mask >> c & 1)) = 1 ] && partner=$c; done
      fi
      { [ "$type" = ai ] || [ "$b" = 0 ]; } && arms="$arms tcm:$b/evicted"
    done
    step "vload-tcm-$type" on "$type" "$measured" "$here/vload_probe" "$load_effect" 65536 base/evicted $arms \
      > "$out/vload-tcm-$type.txt" 2>&1 || true
    step "vload-tcm-own-$type" on "$type" "$measured" "$here/vload_probe" "$load_effect" 65536 "tcm:$own/evicted" \
      "tcm:$own/scalar-read" "tcm:$own/scalar-dirty" "tcm:$own/flush" "tcm:$own/vector-dirty" \
      > "$out/vload-tcm-own-$type.txt" 2>&1 || true
  fi

  : > "$out/vshare-$type.txt"
  for sibling in $partner $same_l2 $other_l2; do
    for pair in fma:fma fma:load load:fma load:load strided:strided fma:strided; do
      step "vshare-$type-$pair-$sibling" on "$type" "$list" "$here/vshare_probe" "$share_effect" "$share_window" \
        "${pair%%:*}@$measured" "${pair##*:}@$sibling" >> "$out/vshare-$type.txt" 2>&1 || true
    done
  done
  for threads in 2 4 8; do
    siblings=$(for c in $cpus; do [ "$c" != "$measured" ] && echo "fma@$c"; done | head -$((threads - 1)))
    [ "$(echo "$siblings" | wc -l)" = $((threads - 1)) ] || continue
    step "vshare-$type-fma-$threads" on "$type" "$list" "$here/vshare_probe" "$share_effect" "$share_window" \
      "fma@$measured" $siblings >> "$out/vshare-$type.txt" 2>&1 || true
  done

  step "rvv-bench-$type" on "$type" "$measured" /usr/bin/env "RVV_BENCH_ONLY=$only" "$here/rvv_bench" \
    > "$out/rvv-bench-$type.html" 2>&1 || true
done
echo "total $(($(date +%s) - start))" >> "$out/wall.txt"
tar -C "$(dirname "$out")" -czf "$out.tar.gz" "$(basename "$out")"
echo "run.sh: $out.tar.gz ($(($(date +%s) - start)) s)"
exit 0
}
