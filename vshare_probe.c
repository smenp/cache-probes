/* vshare_probe: does a RISC-V vector loop on one logical CPU slow down while vector loops run on other named CPUs;
 * that is, do those CPUs share a vector resource that the loop uses (a datapath, a load path, a local-memory bank).
 *
 *   vshare_probe EFFECT WINDOW KIND@CPU KIND@CPU...
 *
 * The first KIND@CPU is the measured thread; the others are its siblings. Every thread is pinned to its CPU for
 * the whole run. KIND (every op e32, m1, vl = VLMAX):
 *   fma      twelve independent vfmacc.vv a step: bound by the floating-point datapath
 *   load     vle32 over a private 16 KiB buffer (within any first-level data cache with vector loads), four
 *            destination registers in turn: bound by unit-stride loads
 *   strided  vlse32 at 64 B over a private 16 KiB buffer: bound by the strided-load path
 *
 * Two arms: alone (the measured thread runs, its siblings wait) and together (all run). A sample of an arm is one
 * window of WINDOW seconds during which the arm's threads run their loops from a common start; each thread's sample
 * is its cycles per op over the window, from its own user-mode cycle count read through the kernel (correct across
 * context switches, probe_os.h). Waiting threads spin on a flag with scalar loads alone. The run takes n samples of
 * each arm in rounds, the order of the two arms alternating round by round.
 *
 * The decision: the measured thread shares with its siblings when the Mann-Whitney count of (together, alone)
 * sample pairs with the together sample slower reaches the critical count, the least that equally likely
 * orderings of the 2n samples reach with probability at most family_false_rate over the run's two tests (slower and
 * faster), and the together median is at least 1 + EFFECT times the alone median. EFFECT and WINDOW have no
 * default: the size of a slowdown that matters, and how long a window must be to average over the system's own
 * disturbances, are the asker's.
 *
 * Output: one line per arm with the measured thread's median, least and greatest cycles per op and clock; the
 * siblings' median cycles per op together; the verdict.
 *
 * Linux on RISC-V with the V extension only. */
#define _GNU_SOURCE
#include <pthread.h>
#include <stdatomic.h>

#include "probe_os.h"

#if !defined(__linux__) || !defined(__riscv) || !defined(__riscv_vector)
#error "vshare_probe needs Linux on RISC-V with the V extension"
#endif

static const double family_false_rate = 1e-3;
enum { buffer_bytes = 16 << 10, most_threads = 64, most_samples = 64 };
enum kind { FMA, LOAD, STRIDED, kinds };
static const char *const kind_names[kinds] = {"fma", "load", "strided"};

struct worker {
  enum kind kind;
  int cpu;
  pthread_t thread;
  char uarch[128];
  uint64_t ops, cycles; /* of the current window */
  double seconds;
};

static struct worker workers[most_threads];
static unsigned worker_count;
static atomic_uint window;       /* incremented to start a window */
static atomic_uint active_count; /* threads 0 .. active_count - 1 run in the current window */
static atomic_int stop;
static atomic_uint done;

/* One step of the kind's loop; returns its op count. */
static long step(enum kind k, unsigned char *buffer, long vb) {
  long n = 0;
  switch (k) {
    case FMA:
      __asm__ volatile(".irp d,8,10,12,14,16,18,20,22,24,26,28,30\n vfmacc.vv v\\d, v2, v4\n .endr" ::: "v8", "v10",
                       "v12", "v14", "v16", "v18", "v20", "v22", "v24", "v26", "v28", "v30");
      return 12;
    case LOAD:
      for (long off = 0; off < buffer_bytes; off += 4 * vb, n += 4)
        __asm__ volatile("vle32.v v8, (%0)\n vle32.v v10, (%1)\n vle32.v v12, (%2)\n vle32.v v14, (%3)" ::"r"(
                             buffer + off),
                         "r"(buffer + off + vb), "r"(buffer + off + 2 * vb), "r"(buffer + off + 3 * vb)
                         : "v8", "v10", "v12", "v14", "memory");
      return n;
    case STRIDED:
      for (long off = 0; off + vb / 4 * 64 <= buffer_bytes; off += vb / 4 * 64, ++n)
        __asm__ volatile("vlse32.v v8, (%0), %1" ::"r"(buffer + off), "r"(64L) : "v8", "memory");
      return n;
    case kinds: break;
  }
  return 0;
}

static void *work(void *argument) {
  struct worker *w = argument;
  if (pin(w->cpu) != 0) {
    fprintf(stderr, "vshare_probe: cannot pin a thread to CPU %d\n", w->cpu);
    exit(1);
  }
  cpu_field(w->cpu, "uarch", w->uarch, sizeof w->uarch);
  unsigned char *buffer = aligned_alloc(64, buffer_bytes);
  memset(buffer, 0, buffer_bytes);
  long vb = vlenb();
  struct cycle_counter counter = cycles_open_kernel();
  unsigned seen = 0, index = (unsigned)(w - workers);
  for (;;) {
    while (atomic_load(&window) == seen) {}
    seen = atomic_load(&window);
    if (index < atomic_load(&active_count)) {
      uint64_t ops = 0, c0 = cycles_total(&counter);
      /* After the read: Linux discards a thread's vector state at every system call (vtype becomes vill). */
      __asm__ volatile("vsetvli zero, %0, e32, m1, ta, ma\n vmv.v.i v2, 0\n vmv.v.i v4, 0" ::"r"(-1L) : "v2", "v4");
      double t0 = now();
      while (!atomic_load_explicit(&stop, memory_order_relaxed)) ops += (uint64_t)step(w->kind, buffer, vb);
      w->cycles = cycles_total(&counter) - c0;
      w->seconds = now() - t0;
      w->ops = ops;
    }
    atomic_fetch_add(&done, 1);
  }
  return NULL;
}

/* Runs one window with threads 0 .. active - 1. */
static void run_window(unsigned active, double seconds) {
  atomic_store(&active_count, active);
  atomic_store(&stop, 0);
  atomic_store(&done, 0);
  atomic_fetch_add(&window, 1);
  struct timespec wait = {(time_t)seconds, (long)((seconds - (double)(time_t)seconds) * 1e9)};
  nanosleep(&wait, NULL);
  atomic_store(&stop, 1);
  while (atomic_load(&done) < worker_count) {}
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

/* The least n whose critical count, at family_false_rate over `tests`, stays reachable with one disturbed sample
 * in each arm. */
static void test_for(double tests, unsigned *n_out, unsigned *critical_out) {
  const double rate = family_false_rate / tests;
  for (unsigned n = 2; n <= most_samples; ++n) {
    unsigned critical = n * n + 1;
    while (critical > 0 && tail_fraction(n, n, critical - 1) <= rate) --critical;
    if (critical <= n * n - (2 * n - 1)) {
      *n_out = n;
      *critical_out = critical;
      return;
    }
  }
  *n_out = most_samples;
  *critical_out = most_samples * most_samples;
}

int main(int argc, char **argv) {
  double effect = argc > 4 ? atof(argv[1]) : 0, seconds = argc > 4 ? atof(argv[2]) : 0;
  worker_count = argc > 4 ? (unsigned)(argc - 3) : 0;
  if (effect <= 0 || seconds <= 0 || worker_count < 2 || worker_count > most_threads) {
    fprintf(stderr, "usage: vshare_probe EFFECT WINDOW fma|load|strided@CPU fma|load|strided@CPU... (the first is "
                    "measured; 1 to %d siblings)\n", most_threads - 1);
    return 2;
  }
  char config[1024] = "";
  for (unsigned i = 0; i < worker_count; ++i) {
    char kind[16];
    struct worker *w = &workers[i];
    if (sscanf(argv[3 + i], "%15[a-z]@%d", kind, &w->cpu) != 2) {
      fprintf(stderr, "vshare_probe: %s is not KIND@CPU\n", argv[3 + i]);
      return 2;
    }
    w->kind = kinds;
    for (int k = 0; k < kinds; ++k)
      if (!strcmp(kind, kind_names[k])) w->kind = (enum kind)k;
    if (w->kind == kinds) {
      fprintf(stderr, "vshare_probe: unknown kind %s\n", kind);
      return 2;
    }
    snprintf(config + strlen(config), sizeof config - strlen(config), "%s%s", i ? "," : "", argv[3 + i]);
  }
  unsigned n, critical;
  test_for(2, &n, &critical);
  for (unsigned i = 0; i < worker_count; ++i) pthread_create(&workers[i].thread, NULL, work, &workers[i]);
  run_window(worker_count, seconds); /* every thread started, pinned and warm before the first sample */

  enum { alone, together, arms };
  static const char *const arm_names[arms] = {"alone", "together"};
  double t[arms][most_samples], clock[arms][most_samples], siblings[most_samples];
  for (unsigned r = 0; r < n; ++r)
    for (unsigned j = 0; j < arms; ++j) {
      unsigned arm = (r + j) % arms;
      run_window(arm == alone ? 1 : worker_count, seconds);
      t[arm][r] = (double)workers[0].cycles / (double)workers[0].ops;
      clock[arm][r] = (double)workers[0].cycles / workers[0].seconds / 1e9;
      if (arm == together) {
        double s[most_threads];
        for (unsigned i = 1; i < worker_count; ++i) s[i - 1] = (double)workers[i].cycles / (double)workers[i].ops;
        siblings[r] = quantile(s, worker_count - 1, 0.5);
      }
    }
  unsigned slower = 0, faster = 0;
  for (unsigned i = 0; i < n; ++i)
    for (unsigned j = 0; j < n; ++j) {
      slower += t[together][i] > t[alone][j];
      faster += t[together][i] < t[alone][j];
    }
  double ratio = quantile(t[together], n, 0.5) / quantile(t[alone], n, 0.5);
  const char *verdict = slower >= critical && ratio >= 1 + effect          ? "SHARES"
                        : faster >= critical && ratio <= 1 / (1 + effect) ? "FASTER TOGETHER"
                                                                          : "-";
  for (int a = 0; a < arms; ++a)
    printf("config %s measured %s@%d (%s) arm %-8s | cycles/op median %.3f least %.3f greatest %.3f | clock %.3f "
           "GHz\n",
           config, kind_names[workers[0].kind], workers[0].cpu, workers[0].uarch, arm_names[a], quantile(t[a], n, 0.5),
           quantile(t[a], n, 0), quantile(t[a], n, 1), quantile(clock[a], n, 0.5));
  printf("config %s | siblings' median cycles/op together %.3f | together/alone %.3f U slower %u faster %u of %u, "
         "critical %u | %s\n",
         config, quantile(siblings, n, 0.5), ratio, slower, faster, n * n, critical, verdict);
  return 0;
}
