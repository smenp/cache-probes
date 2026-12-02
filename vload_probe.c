/* vload_probe: what a RISC-V vector load costs, by where its line lives and what last touched the line, against a
 * scalar load of the same lines.
 *
 *   vload_probe EFFECT FOOTPRINT ARM ARM...
 *
 * An arm is MEMORY/STATE. MEMORY: base (anonymous memory on base pages), huge (anonymous memory the kernel backs
 * with transparent huge pages; the output says whether it did) or tcm:B (block B of a vendor local-memory device,
 * /dev/tcm on the SpacemiT K3). STATE is what a sample does to every 64-byte line of the footprint before it counts
 * the loop (the line size the probe walks by; cbo.* acts on the Zicbom block, the same 64 bytes on the cores this
 * was written for, printed from the device tree where the OS gives it):
 *   evicted       a scalar load, then scalar loads over four times the first-level data cache, so the line is in
 *                 the next level and not the first (the first level's size is the OS's; without it the state is
 *                 refused)
 *   scalar-read   a scalar load: the line is in the first-level data cache, clean
 *   scalar-dirty  a scalar store of the word it holds: in the first level, dirty
 *   clean         scalar-dirty, then cbo.clean: in the first level, clean, the next level up to date
 *   flush         scalar-dirty, then cbo.flush: in no cache
 *   vector-read   evicted, then one vector load of the whole line: whether a vector load brings the line back
 *   vector-dirty  evicted, then one vector load and store of the whole line
 * (Every state starts from what it names, never from the previous sample's lines: a vector access leaves a line's
 * first-level residency as it found it on some cores, so a vector state not starting from evicted would inherit it.)
 * FOOTPRINT is the bytes each loop covers, at most the smallest memory named.
 *
 * The loops. Vector ones run at e32, m1, vl = VLMAX, each op into the next of eight register groups: an op waits for
 * the previous write of its destination, so with fewer destinations a pass would time the load's latency over the
 * destination count rather than its issue. Op addresses come from a table, loaded by scalar loads (8 bytes an op,
 * the same for every arm).
 *   chase.scalar        dependent scalar loads over the footprint's lines in a random cyclic order
 *   chase.vector        the same chase, each a vle64 at vl 1 whose element moves to the scalar side by vmv.x.s
 *   vlse32.s64          strided, 64 B apart (one element a line), consecutive ops on consecutive line blocks
 *   vlse32.s4096        strided, 4096 B apart, the ops covering each line once (where VLMAX pages fit)
 *   vlse32.same.sS      strided, S = 0, 4, 12, 64, 4096 B apart, every op at the footprint's first byte (as many
 *                       ops as vlse32.s64; where the op's span fits)
 *   vlseg2e32           unit-stride two-field segment load, consecutive ops on consecutive bytes
 *   vle32.walk          unit-stride, consecutive ops on consecutive bytes
 *   vle32.same          unit-stride, every op at the footprint's first byte
 * A "same" loop reads the prepared lines only on its first op: it times the load against a line the previous op
 * read, under the state's first-op cost.
 *
 * A sample prepares the lines into the arm's state (not counted), then counts one pass of the loop with this
 * thread's user-mode cycle counter (probe_os.h), less the counter's own bracket cost, as cycles per op. For each loop
 * the probe takes n samples of every arm, in rounds, each round running every arm once in an order rotated by one
 * from the round before, so drift and periodic disturbance fall on every arm alike.
 *
 * The decision. Each arm is compared with the first. It is slower when the Mann-Whitney count of (arm, first)
 * sample pairs with the arm's slower reaches the critical count, the least that equally likely orderings of the 2n
 * samples reach with probability at most family_false_rate over every test the run makes (two a loop per arm after
 * the first), and its median is at least 1 + EFFECT times the first's; faster likewise with the pairs reversed and
 * the median at most 1 / (1 + EFFECT) times. n is the least for which one disturbed sample in each group (an arm's
 * sample faster than all of the other's, and the reverse) still leaves the critical count reachable. EFFECT has no
 * default: the size of a difference that matters is the asker's.
 *
 * A fault (SIGBUS, SIGSEGV, SIGILL) while preparing or counting an arm (memory the core cannot reach, a cache
 * instruction the kernel does not enable) ends that arm for the run; its rows say which signal.
 *
 * Linux on RISC-V with the V extension only (the counter, the loops and the cache instructions are RISC-V's). */
#define _GNU_SOURCE
#include <setjmp.h>
#include <signal.h>

#include "probe_os.h"

#if !defined(__linux__) || !defined(__riscv) || !defined(__riscv_vector)
#error "vload_probe needs Linux on RISC-V with the V extension"
#endif

/* A policy: at most one run in a thousand reports a difference that the ordering of its samples made by chance. */
static const double family_false_rate = 1e-3;
enum { LINE = 64, most_arms = 16, most_samples = 64 };

/* ---- Memory and line states ---- */

enum state { EVICTED, SCALAR_READ, SCALAR_DIRTY, CLEAN, FLUSH, VECTOR_READ, VECTOR_DIRTY, states };
static const char *const state_names[states] = {"evicted", "scalar-read",  "scalar-dirty", "clean",
                                                "flush",   "vector-read", "vector-dirty"};

struct memory {
  char name[24];
  unsigned char *base;
  size_t bytes;
  void *chase_start;
};

static unsigned char *evict_buffer;
static size_t evict_bytes;

static void scalar_read(const unsigned char *p, size_t bytes) {
  for (size_t i = 0; i < bytes; i += LINE) (void)*(volatile const long *)(p + i);
}

static void prepare(enum state s, unsigned char *p, size_t bytes) {
  switch (s) {
    case EVICTED:
      scalar_read(p, bytes);
      scalar_read(evict_buffer, evict_bytes);
      break;
    case SCALAR_READ: scalar_read(p, bytes); break;
    case SCALAR_DIRTY:
    case CLEAN:
    case FLUSH:
      for (size_t i = 0; i < bytes; i += LINE) *(volatile long *)(p + i) = *(volatile long *)(p + i);
      if (s == CLEAN)
        for (size_t i = 0; i < bytes; i += LINE) __asm__ volatile("cbo.clean (%0)" ::"r"(p + i) : "memory");
      if (s == FLUSH)
        for (size_t i = 0; i < bytes; i += LINE) __asm__ volatile("cbo.flush (%0)" ::"r"(p + i) : "memory");
      __asm__ volatile("fence rw, rw" ::: "memory");
      break;
    case VECTOR_READ:
    case VECTOR_DIRTY:
      scalar_read(p, bytes);
      scalar_read(evict_buffer, evict_bytes);
      /* A whole line at e8, m2: 64 elements fit at every VLEN of 256 bits and more; refused below that. */
      for (size_t i = 0; i < bytes; i += LINE) {
        __asm__ volatile("vsetvli zero, %0, e8, m2, ta, ma\n vle8.v v24, (%1)" ::"r"((long)LINE), "r"(p + i)
                         : "v24", "v25", "memory");
        if (s == VECTOR_DIRTY) __asm__ volatile("vse8.v v24, (%0)" ::"r"(p + i) : "memory");
      }
      break;
    case states: break;
  }
}

/* Writes a random cyclic order of the footprint's lines as pointers in each line's first word; returns the start. */
static void *link_lines(unsigned char *p, size_t bytes) {
  size_t n = bytes / LINE;
  size_t *order = malloc(n * sizeof *order);
  for (size_t i = 0; i < n; ++i) order[i] = i;
  srand(1);
  for (size_t i = n - 1; i > 0; --i) {
    size_t j = (size_t)rand() % (i + 1), t = order[i];
    order[i] = order[j];
    order[j] = t;
  }
  for (size_t i = 0; i < n; ++i) *(void **)(p + order[i] * LINE) = p + order[(i + 1) % n] * LINE;
  void *start = p + order[0] * LINE;
  free(order);
  return start;
}

/* ---- Loops ---- */

static void *chase_scalar(void *p, long n) {
  while (n--) p = *(void *volatile *)p;
  return p;
}

static void *chase_vector(void *p, long n) {
  __asm__ volatile("vsetivli zero, 1, e64, m1, ta, ma");
  while (n--) {
    long next;
    __asm__ volatile("vle64.v v8, (%1)\n vmv.x.s %0, v8" : "=r"(next) : "r"(p) : "v8", "memory");
    p = (void *)next;
  }
  return p;
}

#define VECTOR_PASS(name, load)                                                                                    \
  static void name(const long *addresses, long n, long stride) {                                                  \
    __asm__ volatile("vsetvli zero, %0, e32, m1, ta, ma" ::"r"(-1L));                                             \
    long k = 0;                                                                                                   \
    for (; k + 8 <= n; k += 8)                                                                                    \
      __asm__ volatile("ld t0, 0(%0)\n ld t1, 8(%0)\n ld t2, 16(%0)\n ld t3, 24(%0)\n"                          \
                       "ld t4, 32(%0)\n ld t5, 40(%0)\n ld t6, 48(%0)\n ld a7, 56(%0)\n" load("v8", "t0")        \
                           load("v10", "t1") load("v12", "t2") load("v14", "t3") load("v16", "t4")                 \
                               load("v18", "t5") load("v20", "t6") load("v22", "a7")                               \
                       :                                                                                          \
                       : "r"(addresses + k), "r"(stride)                                                          \
                       : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a7", "v8", "v9", "v10", "v11", "v12", "v13",  \
                         "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "memory");         \
    for (; k < n; ++k)                                                                                            \
      __asm__ volatile("ld t0, 0(%0)\n" load("v24", "t0")                                                         \
                       :                                                                                          \
                       : "r"(addresses + k), "r"(stride)                                                          \
                       : "t0", "v24", "v25", "memory");                                                           \
  }
#define LOAD_STRIDED(reg, base) "vlse32.v " reg ", (" base "), %1\n"
#define LOAD_SEGMENT(reg, base) "vlseg2e32.v " reg ", (" base ")\n"
#define LOAD_UNIT(reg, base) "vle32.v " reg ", (" base ")\n"
VECTOR_PASS(pass_strided, LOAD_STRIDED)
VECTOR_PASS(pass_segment, LOAD_SEGMENT)
VECTOR_PASS(pass_unit, LOAD_UNIT)

enum loop_kind { CHASE_SCALAR, CHASE_VECTOR, STRIDED, SEGMENT, UNIT };
struct loop {
  const char *name;
  enum loop_kind kind;
  long stride; /* strided: bytes between elements */
  int same;    /* every op at the footprint's first byte */
};
static const struct loop loops[] = {
    {"chase.scalar", CHASE_SCALAR, 0, 0},    {"chase.vector", CHASE_VECTOR, 0, 0},
    {"vlse32.s64", STRIDED, 64, 0},          {"vlse32.s4096", STRIDED, 4096, 0},
    {"vlse32.same.s0", STRIDED, 0, 1},       {"vlse32.same.s4", STRIDED, 4, 1},
    {"vlse32.same.s12", STRIDED, 12, 1},     {"vlse32.same.s64", STRIDED, 64, 1},
    {"vlse32.same.s4096", STRIDED, 4096, 1}, {"vlseg2e32", SEGMENT, 0, 0},
    {"vle32.walk", UNIT, 0, 0},              {"vle32.same", UNIT, 0, 1},
};
enum { loop_count = sizeof loops / sizeof *loops };

/* The op addresses of one pass of `l` over `bytes` at `p`; returns the op count, 0 where the loop does not fit. */
static long op_addresses(const struct loop *l, unsigned char *p, size_t bytes, long vlmax, long *out) {
  long n = 0, span;
  switch (l->kind) {
    case STRIDED:
      if (l->same) {
        if ((size_t)(vlmax * l->stride) > bytes || (size_t)(vlmax * LINE) > bytes) return 0;
        for (size_t k = 0; k < bytes / (size_t)(vlmax * LINE); ++k) out[n++] = (long)p;
        return n;
      }
      span = vlmax * l->stride; /* op g + j x groups reads element j x LINE of group g: every line once a pass */
      for (long j = 0; j < l->stride / LINE; ++j)
        for (long g = 0; g < (long)bytes / span; ++g) out[n++] = (long)(p + g * span + j * LINE);
      return n;
    case SEGMENT:
      for (long off = 0; off + vlmax * 8 <= (long)bytes; off += vlmax * 8) out[n++] = (long)(p + off);
      return n;
    case UNIT:
      for (long off = 0; off + vlenb() <= (long)bytes; off += vlenb()) out[n++] = (long)(l->same ? p : p + off);
      return n;
    case CHASE_SCALAR:
    case CHASE_VECTOR: return (long)bytes / LINE;
  }
  return 0;
}

static void run_pass(const struct loop *l, struct memory *m, const long *addresses, long n) {
  switch (l->kind) {
    case CHASE_SCALAR: m->chase_start = chase_scalar(m->chase_start, n); break;
    case CHASE_VECTOR: m->chase_start = chase_vector(m->chase_start, n); break;
    case STRIDED: pass_strided(addresses, n, l->stride); break;
    case SEGMENT: pass_segment(addresses, n, 0); break;
    case UNIT: pass_unit(addresses, n, 0); break;
  }
}

/* ---- Samples and the decision ---- */

struct arm {
  char name[48];
  struct memory *memory;
  enum state state;
  int fault;                  /* the signal that ended the arm, or 0 */
  long n_ops;                 /* ops a pass of the current loop */
  long addresses_at;          /* this arm's op table */
  double t[most_samples];     /* cycles per op */
  double cycles, seconds;     /* sums, for the clock the counter ran at */
};

static sigjmp_buf fault_return;
static void on_fault(int signal_number) { siglongjmp(fault_return, signal_number); }

/* One sample of arm `a` on loop `l` into slot r; returns 0, or the signal that ended it. */
static int sample(struct arm *a, const struct loop *l, const struct cycle_counter *c, const long *table, int r) {
  int signal_number = sigsetjmp(fault_return, 1);
  if (signal_number) return signal_number;
  prepare(a->state, a->memory->base, a->memory->bytes);
  double t0 = now();
  uint64_t c0 = cycles_now(c);
  run_pass(l, a->memory, table + a->addresses_at, a->n_ops);
  uint64_t c1 = cycles_now(c);
  a->seconds += now() - t0;
  a->cycles += (double)(c1 - c0);
  a->t[r] = (double)(c1 - c0 - c->bracket_cost) / (double)a->n_ops;
  return 0;
}

static int ascending(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
static double quantile(const double *x, unsigned n, double q) {
  double s[most_samples];
  memcpy(s, x, n * sizeof *x);
  qsort(s, n, sizeof *s, ascending);
  return s[(unsigned)(q * (n - 1) + 0.5)];
}

/* The fraction of the orderings of n and m samples, all equally likely, whose count of (first group, second group)
 * pairs with the first-group sample slower is at least u (the Mann-Whitney statistic's tail). */
static double tail_fraction(unsigned n, unsigned m, unsigned u) {
  const unsigned most = n * m + 1;
  double *ways = calloc((size_t)2 * (m + 1) * most, sizeof *ways);
  if (!ways) return 1;
#define WAYS(i, j, v) ways[(((size_t)((i) % 2) * (m + 1)) + (j)) * most + (v)]
  for (unsigned i = 0; i <= n; ++i)
    for (unsigned j = 0; j <= m; ++j)
      for (unsigned v = 0; v < most; ++v) {
        double w = (i == 0 || j == 0) ? (v == 0) : 0;
        if (i > 0 && j > 0) w = (v >= j ? WAYS(i - 1, j, v - j) : 0) + WAYS(i, j - 1, v);
        WAYS(i, j, v) = w;
      }
  double all = 0, at_least = 0;
  for (unsigned v = 0; v < most; ++v) {
    all += WAYS(n, m, v);
    if (v >= u) at_least += WAYS(n, m, v);
  }
#undef WAYS
  free(ways);
  return at_least / all;
}

struct test {
  unsigned n, critical;
};
/* The least n whose critical count, at family_false_rate over `tests`, stays reachable with one disturbed sample
 * in each group (n - 1 + n - 1 + 1 pairs lost). */
static struct test test_for(double tests) {
  const double rate = family_false_rate / tests;
  for (unsigned n = 2; n <= most_samples; ++n) {
    unsigned critical = n * n + 1;
    while (critical > 0 && tail_fraction(n, n, critical - 1) <= rate) --critical;
    if (critical <= n * n - (2 * n - 1)) return (struct test){n, critical};
  }
  return (struct test){most_samples, most_samples * most_samples};
}

static unsigned pairs_slower(const double *a, const double *b, unsigned n) {
  unsigned u = 0;
  for (unsigned i = 0; i < n; ++i)
    for (unsigned j = 0; j < n; ++j) u += a[i] > b[j];
  return u;
}

/* ---- Setup ---- */

static struct memory memories[most_arms];
static unsigned memory_count;

static struct memory *memory_named(const char *name, size_t footprint) {
  for (unsigned i = 0; i < memory_count; ++i)
    if (!strcmp(memories[i].name, name)) return &memories[i];
  struct memory *m = &memories[memory_count];
  snprintf(m->name, sizeof m->name, "%s", name);
  unsigned block;
  int granted = 0;
  size_t bytes = 0;
  if (!strcmp(name, "base") || !strcmp(name, "huge")) {
    m->base = map(footprint, !strcmp(name, "huge"), &granted);
    bytes = footprint;
    printf("memory %s: %zu bytes at %p, transparent huge pages %s\n", name, footprint, (void *)m->base,
           granted ? "granted" : "not granted");
  } else if (sscanf(name, "tcm:%u", &block) == 1) {
    m->base = map_local(block, &bytes);
    printf("memory %s: %zu bytes at %p\n", name, bytes, (void *)m->base);
  }
  if (!m->base || bytes < footprint) {
    fprintf(stderr, "vload_probe: memory %s unavailable or smaller than the footprint\n", name);
    exit(2);
  }
  m->bytes = footprint;
  ++memory_count;
  return m;
}

int main(int argc, char **argv) {
  double effect = argc > 4 ? atof(argv[1]) : 0;
  size_t footprint = argc > 4 ? strtoul(argv[2], NULL, 0) : 0;
  unsigned arm_count = argc > 4 ? (unsigned)(argc - 3) : 0;
  if (effect <= 0 || footprint < 4096 || footprint % 4096 || arm_count < 2 || arm_count > most_arms) {
    fprintf(stderr, "usage: vload_probe EFFECT FOOTPRINT MEMORY/STATE MEMORY/STATE... (2 to %d arms; FOOTPRINT a "
                    "multiple of 4096; MEMORY base|huge|tcm:B; STATE evicted|scalar-read|scalar-dirty|clean|flush|"
                    "vector-read|vector-dirty)\n", most_arms);
    return 2;
  }
  place();
  int cpu = sched_getcpu();
  char uarch[128], marchid[64];
  cpu_field(cpu, "uarch", uarch, sizeof uarch);
  cpu_field(cpu, "marchid", marchid, sizeof marchid);
  long vlmax;
  __asm__ volatile("vsetvli %0, zero, e32, m1, ta, ma" : "=r"(vlmax));
  printf("machine cpu %d uarch %s marchid %s vlenb %ld vlmax(e32 m1) %ld\n", cpu, uarch, marchid, vlenb(), vlmax);
  if (vlenb() < LINE / 2) {
    fprintf(stderr, "vload_probe: VLEN below 256 bits; the vector states load a line at e8 m2\n");
    return 2;
  }
  struct cache caches[most_caches];
  const struct cache *l1d = find_cache(caches, os_caches(caches), 1, 'D');
  struct local_block blocks[most_local_blocks];
  local_blocks(blocks);

  static struct arm arms[most_arms];
  for (unsigned i = 0; i < arm_count; ++i) {
    char memory[24], state[24];
    if (sscanf(argv[3 + i], "%23[^/]/%23s", memory, state) != 2) {
      fprintf(stderr, "vload_probe: %s is not MEMORY/STATE\n", argv[3 + i]);
      return 2;
    }
    struct arm *a = &arms[i];
    snprintf(a->name, sizeof a->name, "%s", argv[3 + i]);
    a->state = states;
    for (int s = 0; s < states; ++s)
      if (!strcmp(state, state_names[s])) a->state = (enum state)s;
    int evicts = a->state == EVICTED || a->state == VECTOR_READ || a->state == VECTOR_DIRTY;
    if (a->state == states || (evicts && (!l1d || !l1d->size))) {
      fprintf(stderr, "vload_probe: state %s unknown, or evicting without a first-level size from the OS\n", state);
      return 2;
    }
    a->memory = memory_named(memory, footprint);
  }
  if (l1d && l1d->size) {
    evict_bytes = 4 * l1d->size;
    int granted;
    evict_buffer = map(evict_bytes, 0, &granted);
  }

  struct sigaction sa;
  memset(&sa, 0, sizeof sa);
  sa.sa_handler = on_fault;
  sa.sa_flags = SA_NODEFER;
  sigaction(SIGBUS, &sa, NULL);
  sigaction(SIGSEGV, &sa, NULL);
  sigaction(SIGILL, &sa, NULL);
  for (unsigned i = 0; i < memory_count; ++i) {
    int signal_number = sigsetjmp(fault_return, 1);
    if (signal_number) {
      printf("memory %s: linking its lines took signal %d\n", memories[i].name, signal_number);
      for (unsigned a = 0; a < arm_count; ++a)
        if (arms[a].memory == &memories[i]) arms[a].fault = signal_number;
      continue;
    }
    memories[i].chase_start = link_lines(memories[i].base, footprint);
  }

  struct cycle_counter counter = cycles_open();
  const struct test test = test_for(2.0 * (arm_count - 1) * loop_count);
  printf("decide: %u samples an arm a loop, a difference at U >= %u of %u pairs and a median ratio of at least %.3f "
         "(%u tests at family false-positive rate %g)\n",
         test.n, test.critical, test.n * test.n, 1 + effect, 2 * (arm_count - 1) * loop_count, family_false_rate);
  /* Every arm's op table, side by side: the most ops a pass holds is a unit-stride walk at the narrowest vector
   * register the V extension allows (16 bytes). */
  long *table = malloc(sizeof(long) * arm_count * (footprint / 16));

  for (unsigned li = 0; li < loop_count; ++li) {
    const struct loop *l = &loops[li];
    long fits = 1;
    for (unsigned i = 0; i < arm_count; ++i) {
      arms[i].addresses_at = (long)(i * (footprint / 16));
      arms[i].n_ops = op_addresses(l, arms[i].memory->base, footprint, vlmax, table + arms[i].addresses_at);
      arms[i].cycles = arms[i].seconds = 0;
      fits &= arms[i].n_ops > 0;
    }
    if (!fits) continue;
    for (unsigned r = 0; r < test.n; ++r)
      for (unsigned j = 0; j < arm_count; ++j) {
        struct arm *a = &arms[(r + j) % arm_count];
        if (!a->fault) a->fault = sample(a, l, &counter, table, (int)r);
      }
    const struct arm *first = &arms[0];
    for (unsigned i = 0; i < arm_count; ++i) {
      const struct arm *a = &arms[i];
      printf("loop %-18s arm %-24s ops %6ld", l->name, a->name, a->n_ops);
      if (a->fault) {
        printf(" | signal %d\n", a->fault);
        continue;
      }
      double med = quantile(a->t, test.n, 0.5);
      printf(" | cycles/op median %9.2f p10 %9.2f p90 %9.2f | clock %.3f GHz", med, quantile(a->t, test.n, 0.1),
             quantile(a->t, test.n, 0.9), a->cycles / a->seconds / 1e9);
      if (i > 0 && !first->fault) {
        double ratio = med / quantile(first->t, test.n, 0.5);
        unsigned slower = pairs_slower(a->t, first->t, test.n), faster = pairs_slower(first->t, a->t, test.n);
        const char *verdict = slower >= test.critical && ratio >= 1 + effect   ? "SLOWER"
                              : faster >= test.critical && ratio <= 1 / (1 + effect) ? "FASTER"
                                                                                    : "-";
        printf(" | vs %s %.3f U slower %u faster %u | %s", first->name, ratio, slower, faster, verdict);
      }
      printf("\n");
    }
    fflush(stdout);
  }
  return 0;
}
