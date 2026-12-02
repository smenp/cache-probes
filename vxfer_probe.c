/* vxfer_probe: the latency, in cycles, of dependent chains that cross between a RISC-V core's scalar and vector
 * registers, alone and through memory, so that a vector load's latency can be told apart from the move of its
 * result to the scalar side.
 *
 *   vxfer_probe
 *
 * Every chain runs at e64, m1, vl 1, eight links a loop trip, over one 64-byte line whose first word holds its own
 * address and whose second holds 0. A row is the median, least and greatest over 31 trials of cycles per link, each
 * trial about 2e5 cycles (this thread's user-mode cycle counter, probe_os.h), the loop's addi and bnez included (two
 * instructions per eight links). A chain that reads memory runs twice, its line prepared before every trial: "in l1"
 * after a scalar load of the line (in the first-level data cache), "flushed" after cbo.flush (in no cache; the
 * trial's first link fetches it). On some cores a vector load reads a line differently while the first level holds
 * it, and what holds it after a trial is not the same on every core, so the state is set, not inherited. Trials are
 * short so that the state a trial starts in is the state it measures.
 *
 *   ld                        a scalar load of the line: the first-level hit latency
 *   ld+vsetivli               the same with a vsetivli beside it, which depends on nothing
 *   vmv.s.x+vmv.x.s           scalar to vector and back: the round trip of the two moves
 *   vmv.v.x+vmv.x.s           the same through a splat
 *   vmv.s.x+vadd.vi+vmv.x.s   and with one, then four (below) vector adds between: the slope is an add's latency
 *   vmv.s.x+4vadd.vi+vmv.x.s
 *   vle64+vmv.x.s             a vector load of the line and the move of its element: the chase of a vector load
 *   vsetivli+vle64+vmv.x.s    the same with a vsetivli before each load, as a loop that sets its type per access
 *   ld+vle64+vmv.x.s          a scalar load of the line's second word before each vector load, so the line is in the
 *                             first-level data cache when the vector load reads it
 *   vluxei64                  an indexed load whose index is the previous load's result: a vector load's latency with
 *                             no move between the files (at vl 1 of VLMAX slots)
 *   sd+vle64+vmv.x.s          a scalar store of the address, a vector load of it, the move back: store to vector load
 *   vmv.s.x+vse64+ld          a vector store, a scalar load of it: vector store to scalar load
 *
 * The vector load's own latency lies between vle64+vmv.x.s less the round trip and vle64+vmv.x.s less one cycle (the
 * move from vector to scalar takes at least one and at most the round trip less the move the other way).
 *
 * Linux on RISC-V with the V extension only. */
#define _GNU_SOURCE
#include "probe_os.h"

#if !defined(__linux__) || !defined(__riscv) || !defined(__riscv_vector)
#error "vxfer_probe needs Linux on RISC-V with the V extension"
#endif

enum { trials = 31, links_per_trip = 8 };
static const double trial_cycles = 2e5; /* the bracket's cost vanishes; most trials see no interrupt */

#define CHAIN(name, setup, link)                                                                          \
  static void name(long trips, long *line) {                                                              \
    __asm__ volatile("vsetivli zero, 1, e64, m1, ta, ma\n mv a0, %1\n vmv.v.i v8, 0\n" setup               \
                     "1:\n .rept 8\n" link "\n .endr\n addi %0, %0, -1\n bnez %0, 1b\n"                     \
                     : "+r"(trips)                                                                        \
                     : "r"(line)                                                                          \
                     : "a0", "a1", "v8", "v9", "memory");                                                  \
  }
CHAIN(scalar_load, "", "ld a0, 0(a0)")
CHAIN(scalar_load_vset, "", "ld a0, 0(a0)\n vsetivli zero, 1, e64, m1, ta, ma")
CHAIN(s2v_v2x, "", "vmv.s.x v8, a0\n vmv.x.s a0, v8")
CHAIN(splat_v2x, "", "vmv.v.x v8, a0\n vmv.x.s a0, v8")
CHAIN(s2v_add_v2x, "", "vmv.s.x v8, a0\n vadd.vi v8, v8, 0\n vmv.x.s a0, v8")
CHAIN(s2v_add4_v2x, "", "vmv.s.x v8, a0\n .rept 4\n vadd.vi v8, v8, 0\n .endr\n vmv.x.s a0, v8")
CHAIN(vle_v2x, "", "vle64.v v8, (a0)\n vmv.x.s a0, v8")
CHAIN(vset_vle_v2x, "", "vsetivli zero, 1, e64, m1, ta, ma\n vle64.v v8, (a0)\n vmv.x.s a0, v8")
CHAIN(ld_vle_v2x, "", "ld a1, 8(a0)\n vle64.v v8, (a0)\n vmv.x.s a0, v8")
CHAIN(vluxei, "addi a1, %1, 8\n", "vluxei64.v v8, (a1), v8")
CHAIN(sd_vle_v2x, "", "sd a0, 0(a0)\n vle64.v v8, (a0)\n vmv.x.s a0, v8")
CHAIN(s2v_vse_ld, "", "vmv.s.x v8, a0\n vse64.v v8, (a0)\n ld a0, 0(a0)")

static const struct {
  const char *name;
  void (*run)(long, long *);
  int memory; /* reads the line: runs in both line states */
} chains[] = {
    {"ld", scalar_load, 1},
    {"ld+vsetivli", scalar_load_vset, 1},
    {"vmv.s.x+vmv.x.s", s2v_v2x, 0},
    {"vmv.v.x+vmv.x.s", splat_v2x, 0},
    {"vmv.s.x+vadd.vi+vmv.x.s", s2v_add_v2x, 0},
    {"vmv.s.x+4vadd.vi+vmv.x.s", s2v_add4_v2x, 0},
    {"vle64+vmv.x.s", vle_v2x, 1},
    {"vsetivli+vle64+vmv.x.s", vset_vle_v2x, 1},
    {"ld+vle64+vmv.x.s", ld_vle_v2x, 1},
    {"vluxei64", vluxei, 1},
    {"sd+vle64+vmv.x.s", sd_vle_v2x, 1},
    {"vmv.s.x+vse64+ld", s2v_vse_ld, 1},
};

enum line_state { in_l1, flushed, line_states };
static const char *const line_state_names[line_states] = {"in l1", "flushed"};

static void prepare(long *line, enum line_state s) {
  line[0] = (long)line; /* a store link writes the line's own address back; restored alike for every trial */
  line[1] = 0;
  if (s == flushed) __asm__ volatile("cbo.flush (%0)\n fence rw, rw" ::"r"(line) : "memory");
  else (void)*(volatile long *)line;
}

static int ascending(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

int main(void) {
  place();
  int cpu = sched_getcpu();
  char uarch[128], marchid[64];
  cpu_field(cpu, "uarch", uarch, sizeof uarch);
  cpu_field(cpu, "marchid", marchid, sizeof marchid);
  printf("machine cpu %d uarch %s marchid %s vlenb %ld\n", cpu, uarch, marchid, vlenb());
  static long line[8] __attribute__((aligned(64)));
  struct cycle_counter counter = cycles_open();
  for (size_t i = 0; i < sizeof chains / sizeof *chains; ++i)
    for (int s = 0; s < (chains[i].memory ? line_states : 1); ++s) {
      prepare(line, (enum line_state)s);
      uint64_t c0 = cycles_now(&counter);
      chains[i].run(64, line);
      long trips = (long)(trial_cycles / ((double)(cycles_now(&counter) - c0) / 64)) + 1;
      double per_link[trials];
      for (int t = 0; t < trials; ++t) {
        prepare(line, (enum line_state)s);
        c0 = cycles_now(&counter);
        chains[i].run(trips, line);
        per_link[t] = (double)(cycles_now(&counter) - c0 - counter.bracket_cost) / ((double)trips * links_per_trip);
      }
      qsort(per_link, trials, sizeof *per_link, ascending);
      printf("chain %-26s line %-8s cycles/link median %8.3f least %8.3f greatest %8.3f\n", chains[i].name,
             chains[i].memory ? line_state_names[s] : "-", per_link[trials / 2], per_link[0], per_link[trials - 1]);
      fflush(stdout);
    }
  return 0;
}
