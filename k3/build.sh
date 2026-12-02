#!/bin/sh
# build.sh OUT_DIR: builds the K3 bundle on any host with a riscv64 Linux cross compiler, so the board needs none.
#   CC  (required) a riscv64 Linux GCC that links static programs, e.g. riscv64-linux-gnu-gcc
#   M4  (default m4) the macro processor rvv-bench's generator needs
# Every program is static, for rv64gcv (ai_exec for rv64gc, with no vector instruction: see ai_exec.c). rvv-bench is
# fetched at a fixed commit and patched (rvv-bench-only.patch), never vendored. OUT_DIR/k3-probes.tar.gz holds the
# programs, run.sh and identity.sh; OUT_DIR/k3-probes.sha256 the checksum of every file in it.
{ # read whole before any of it runs
set -eu
out=${1:?usage: CC=riscv64-...-gcc build.sh OUT_DIR}
: "${CC:?set CC to a riscv64 Linux cross GCC}"
m4=${M4:-m4}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(dirname "$here")
rvv_bench_commit=d661467d6328fb727965a2af6dd84454cc0a9fc1
mkdir -p "$out/k3-probes"
stage=$(cd "$out/k3-probes" && pwd)
for probe in vload_probe vxfer_probe vshare_probe; do
  "$CC" -O2 -std=gnu11 -static -march=rv64gcv_zicbom -Wall -Wextra -pthread -o "$stage/$probe" "$repo/$probe.c" -lm
done
"$CC" -O2 -march=rv64gc -mabi=lp64d -static -nostdlib -ffreestanding -fno-builtin -fno-stack-protector -fno-pie \
  -no-pie -Wall -Wextra -Werror -o "$stage/ai_exec" "$here/ai_exec.c"
# ai_exec must hold no vector instruction (its whole purpose): refuse a build that does.
objdump=$(echo "$CC" | sed 's/gcc$/objdump/')
if "$objdump" -d "$stage/ai_exec" | grep -qE '^ +[0-9a-f]+:[[:space:]]+[0-9a-f]+[[:space:]]+v[a-z]'; then
  echo "build.sh: ai_exec holds a vector instruction" >&2
  exit 1
fi
src=$out/rvv-bench
if [ ! -d "$src/.git" ]; then
  git clone -q https://github.com/camel-cdr/rvv-bench.git "$src"
fi
git -C "$src" checkout -q --force "$rvv_bench_commit"
git -C "$src" apply "$here/rvv-bench-only.patch"
rvv=$src/instructions/rvv
"$m4" "$rvv/gen.S" > "$out/rvv_bench_main.S"
# USE_PERF_EVENT_SLOW: cycles from perf_event_open, since the K3's kernel traps rdcycle in user mode.
"$CC" -march=rv64gcv -O3 -DUSE_PERF_EVENT_SLOW -static -I"$rvv" -o "$stage/rvv_bench" "$out/rvv_bench_main.S" \
  "$rvv/main.c"
git -C "$src" checkout -q --force "$rvv_bench_commit"
cp "$here/run.sh" "$here/identity.sh" "$stage/"
(cd "$stage" && sha256sum ai_exec vload_probe vxfer_probe vshare_probe rvv_bench run.sh identity.sh) \
  > "$out/k3-probes.sha256"
tar -C "$out" -czf "$out/k3-probes.tar.gz" k3-probes
echo "build.sh: $out/k3-probes.tar.gz"
exit 0
}
