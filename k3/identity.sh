#!/bin/sh
# identity.sh: what identifies this board, its firmware, kernel and cores, as any user can read it; one text report
# on standard output, each line labelled. A field the system does not let an ordinary user read says so.
{ # read whole before any of it runs
section() { printf '\n== %s\n' "$1"; }
show() { # show LABEL FILE: the file's text, NUL-separated device-tree strings as spaces
  if [ -r "$2" ]; then printf '%s: %s\n' "$1" "$(tr '\0' ' ' < "$2")"; else printf '%s: unreadable (%s)\n' "$1" "$2"; fi
}
section board
show model /proc/device-tree/model
show compatible /proc/device-tree/compatible
show serial-number /proc/device-tree/serial-number
show u-boot /proc/device-tree/chosen/u-boot,version
section firmware
# The SBI implementation and version, as the kernel logged them at boot.
{ journalctl -k -b --no-pager 2>/dev/null || dmesg 2>/dev/null; } > "${TMPDIR:-.}/identity.$$.log"
if [ -s "${TMPDIR:-.}/identity.$$.log" ]; then
  grep -iE 'SBI (specification|implementation)|OpenSBI|tcm|set_ai_thread|hmp' "${TMPDIR:-.}/identity.$$.log" | head -20
else
  echo "kernel log: unreadable by this user (journalctl -k and dmesg refused)"
fi
rm -f "${TMPDIR:-.}/identity.$$.log"
section kernel
uname -a
show os-release /etc/os-release
show cmdline /proc/cmdline
section harts
# One line per logical CPU: its cpuinfo identity, the vector length its type reports and its clock.
awk -F': *' '/^processor/ {p = $2} /^(uarch|marchid|mimpid|mvendorid)/ {gsub(/\t/, "", $1); v[p] = v[p] " " $1 "=" $2}
  END {for (c in v) print "cpu" c v[c]}' /proc/cpuinfo | sort -V
for p in /sys/devices/system/cpu/cpufreq/policy*; do
  [ -d "$p" ] || continue
  printf '%s: cpus %s governor %s cur %s min %s max %s (kHz)\n' "$(basename "$p")" "$(cat "$p/related_cpus")" \
    "$(cat "$p/scaling_governor")" "$(cat "$p/scaling_cur_freq")" "$(cat "$p/scaling_min_freq")" \
    "$(cat "$p/scaling_max_freq")"
done
for c in /sys/devices/system/cpu/cpu[0-9]*; do
  for i in "$c"/cache/index*; do
    [ -r "$i/level" ] && printf '%s %s: level %s type %s size %s ways %s line %s shared %s\n' "$(basename "$c")" \
      "$(basename "$i")" "$(cat "$i/level")" "$(cat "$i/type")" "$(cat "$i/size")" \
      "$(cat "$i/ways_of_associativity" 2>/dev/null)" "$(cat "$i/coherency_line_size")" "$(cat "$i/shared_cpu_list")"
  done
  show "$(basename "$c") cluster_id" "$c/topology/cluster_id"
done
section memory
show transparent_hugepage /sys/kernel/mm/transparent_hugepage/enabled
show transparent_hugepage-defrag /sys/kernel/mm/transparent_hugepage/defrag
grep -E 'MemTotal|Huge' /proc/meminfo
show perf_event_paranoid /proc/sys/kernel/perf_event_paranoid
show perf_user_access /proc/sys/kernel/perf_user_access
ls -l /dev/tcm /proc/set_ai_thread 2>&1
exit 0
}
