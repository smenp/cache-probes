# cache-probes

Three timing probes of a CPU core's store path, written to run as they are on Linux, macOS and Windows (x86-64 and
AArch64; any other ISA through GCC or Clang), and a workflow that runs them on GitHub's hosted runners. Each probe
answers from timing alone, compares layouts that run the same instructions over the same bytes, pairs and
interleaves its samples within one process, and decides with a Mann-Whitney test at a stated false-positive rate.
Each file's head comment is its full design.

| file | question |
|---|---|
| `store_probe.c` | Does a cache that every store passes through (a write-coalescing cache in front of a write-through first level, say) stall k streams written in lockstep once more of their lines share one of its sets than it has ways? If so, its line, sets and ways. Strides and stream counts are bounded so that the first-level data cache itself is never overflowed. |
| `streamer_probe.c` | How many pages of concurrent streams the second level's stream prefetcher follows before lines arrive on demand, for stores alone and for loads paired with stores, and what a demand line costs against a prefetched one. |
| `crowd_probe.c` | What one visit of a pass pays when it stores more whole lines into one first-level data cache set than the set has ways: the least crowding that costs (the knee) and the extra time per crowded line, in nanoseconds and in instructions of a reference loop shaped like an FFT pass (vector loads, a shuffle, a multiply, a fused multiply-add, an add, a subtract, vector stores). |
| `vload_probe.c` | Linux on RISC-V with V: what a vector load costs against a scalar load of the same lines, by where the line lives (base pages, huge pages, a block of a vendor local-memory device) and what last touched it (evicted from the first level, read or written by scalar code, cleaned, flushed, read or written by vector code); strided, segment and unit-stride loads and a pointer chase, each state or memory compared with the first named in paired, interleaved samples. |
| `vxfer_probe.c` | Linux on RISC-V with V: the latency of chains crossing between scalar and vector registers, alone and through memory, with the line in the first-level cache and flushed, so a vector load's latency is told apart from the move of its result. |
| `vshare_probe.c` | Linux on RISC-V with V: does a vector loop (FMA, unit-stride load, strided load) slow down while the same or another loop runs on named sibling CPUs, alone against together in alternating windows. |
| `probe_os.h` | What the probes ask of the OS and the compiler: a monotonic clock, one logical CPU, memory (with or without transparent huge pages on Linux), every cache record the OS reports, 16-byte vector loads and stores; on RISC-V Linux also the user-mode cycle counter, cpuinfo fields, pinning to a named CPU and the K3's `/dev/tcm` blocks. |
| `k3/` | A bundle for the SpacemiT K3 (X100 and A100 cores): `ai_exec.c` runs a program on the A100s (`/proc/set_ai_thread`, before any vector instruction), `identity.sh` reports board, firmware, kernel and cores, `build.sh` cross-builds everything static and fetches rvv-bench at a fixed commit with `rvv-bench-only.patch`, `run.sh` runs it all on both core types. |
| `loop_insns.py` | Counts the instructions one iteration of `crowd_probe`'s reference loop retires, from a disassembly of the build (GNU objdump, llvm-objdump, otool or dumpbin), so the instruction price is never an assumed count. |

## Running

    cc -O2 -std=gnu11 -o store_probe store_probe.c -lm        # likewise streamer_probe, crowd_probe
    ./store_probe decide
    ./streamer_probe decide 10 4 100
    objdump -d --no-show-raw-insn crowd_probe > crowd.dis
    ./crowd_probe run "$(python3 loop_insns.py crowd.dis reference_loop "$(./crowd_probe fmas)" | tail -n 1)"

Under MSVC: `cl /O2 /std:c11 crowd_probe.c`, then `dumpbin /disasm:nobytes crowd_probe.obj`.

Each probe pins itself to the last logical CPU the process may use (Linux, Windows). macOS has no affinity API; the
probes ask for the highest quality of service, which the scheduler serves on performance cores first, and their
answers are for whichever core ran them.

The geometry each probe uses is the OS's: Linux sysfs, else the device tree the kernel exposes (the firmware's
`d-cache-*`, `next-level-cache` and `riscv,cbom-block-size` properties), macOS `sysctl hw.*` (sizes and the line;
macOS reports no associativity), Windows `GetLogicalProcessorInformationEx`. Every record read is printed with its
source. Where the OS reports no ways, `store_probe` bounds its streams by the least ways of a cache indexed within
the page (size / page) and `crowd_probe` takes the page as the way span. Where it reports less, the probes answer
rather than fail: `store_probe` "none (not measurable ...)" without a first-level size and line, `streamer_probe` the
same without a second level, and `crowd_probe` runs on a stated range and line policy. Each says so in its output.

## The K3 bundle

Build on any host with a riscv64 Linux cross GCC, copy one file, run one line on the board as an ordinary user:

    CC=riscv64-linux-gnu-gcc sh k3/build.sh build      # build/k3-probes.tar.gz, checksums in build/k3-probes.sha256
    scp build/k3-probes.tar.gz k3:
    ssh k3 'tar xzf k3-probes.tar.gz && sh k3-probes/run.sh'

`run.sh` writes `k3-probes/k3-probes-<host>-<time>.tar.gz` (its header lists every file and what it holds). It needs
`taskset` and nothing else beyond a shell; on a board without `/dev/tcm` the local-memory steps are skipped, and
without `/proc/set_ai_thread` only the general-purpose cores run. Linux drops a thread's vector state at every
system call (`vtype` becomes `vill`), so each probe sets its vector type after any call it makes.

rvv-bench (Olaf Bernstein, MIT License) is fetched by `build.sh`, not copied here; `k3/rvv-bench-only.patch` is a
modification of its `instructions/rvv/main.c` under that licence.

## The workflow

`.github/workflows/probes.yml` (manual dispatch; input `runners`: all, hosted or riscv) runs `probe-job.yml` on ubuntu-24.04, ubuntu-24.04-arm,
windows-latest, windows-11-arm, macos-latest and macos-15-intel: the CPU and cache facts the OS reports, the build,
the reference loop's count, `store_probe decide` in 10 fresh processes, `streamer_probe decide 10 4 100` in 5,
`crowd_probe run` in 3, all raw output uploaded as artifacts. A RISC-V job (RISE and Cloud-V runners) runs once their
GitHub Apps are installed on the repository and the repository variable `RISCV_RUNNERS` is `true`.

Hosted runners are shared virtual machines and their CPU model is not promised: read each answer with the CPU the
job reports and with the agreement across its fresh processes.
