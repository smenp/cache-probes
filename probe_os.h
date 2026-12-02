/* probe_os.h: what the probes ask of the operating system and the compiler, one #if block per OS.
 *
 *   now()              seconds, a monotonic clock (clock_gettime, clock_gettime_nsec_np, QueryPerformanceCounter)
 *   clock_granularity  the least nonzero step between two reads of now()
 *   place()            one logical CPU for this thread, printed: the last the process may use on Linux and Windows;
 *                      on macOS, which has no affinity API, the highest quality of service (performance cores first)
 *   map(bytes, huge)   zeroed-then-filled memory; huge = 1 asks Linux for transparent huge pages, 0 forbids them;
 *                      returns whether they were granted (never elsewhere)
 *   os_caches()        every cache record the OS reports for the CPU this runs on, printed as "os cache: ..." lines;
 *                      on Linux from sysfs, else from the firmware's device tree the kernel exposes
 *   peak_rss_kib()     the process's peak resident memory
 *
 * And 16-byte vectors for loads and stores of exactly 16 bytes: GCC vector extensions where the compiler has them,
 * SSE2 or NEON intrinsics under MSVC.
 *
 * Linux on RISC-V adds what the vector-load probes (vload_probe, vxfer_probe, vshare_probe) ask:
 *   cycles_open()      this thread's user-mode cycle counter, read without a system call (cycles_now) or through
 *                      the kernel across context switches (cycles_total); vlenb() the vector register's bytes
 *   cpu_field(cpu, k)  a field of /proc/cpuinfo for one logical CPU (uarch, marchid, ...)
 *   pin(cpu)           this thread on one named logical CPU
 *   local_blocks()     the blocks of a vendor local-memory device (/dev/tcm, SpacemiT K3), each with its physical
 *                      range and the CPUs it serves; map_local(block) maps one into the process */
#ifndef PROBE_OS_H
#define PROBE_OS_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#elif defined(__APPLE__)
#include <pthread.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>
#else
#include <dirent.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#if defined(__riscv)
#include <fcntl.h>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#endif
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define NOINLINE __declspec(noinline)
#define COMPILER_BARRIER() _ReadWriteBarrier()
#if defined(_M_X64)
#include <intrin.h>
typedef __m128i v16;
#define V16_SPLAT(b) _mm_set1_epi8((char)(b))
#define V16_ADD(a, b) _mm_add_epi8((a), (b))
#define V16_LOAD(p) _mm_load_si128((const __m128i *)(p))
#define V16_STORE(p, v) _mm_store_si128((__m128i *)(p), (v))
#elif defined(_M_ARM64)
#include <arm_neon.h>
typedef uint8x16_t v16;
#define V16_SPLAT(b) vdupq_n_u8((uint8_t)(b))
#define V16_ADD(a, b) vaddq_u8((a), (b))
#define V16_LOAD(p) vld1q_u8((const uint8_t *)(p))
#define V16_STORE(p, v) vst1q_u8((uint8_t *)(p), (v))
#endif
#else
#define NOINLINE __attribute__((noinline))
#define COMPILER_BARRIER() __asm__ volatile("" ::: "memory")
typedef unsigned char v16 __attribute__((vector_size(16), aligned(16)));
#define V16_SPLAT(b) ((v16){0} + (unsigned char)(b))
#define V16_ADD(a, b) ((a) + (b))
#define V16_LOAD(p) (*(const v16 *)(p))
#define V16_STORE(p, v) (*(v16 *)(p) = (v))
#endif

/* One cache as the OS reports it; 0 in a field: not reported (ways 0 also for fully associative, said in the printed
 * record). */
struct cache {
  unsigned level;
  char type; /* 'D' data, 'I' instruction, 'U' unified */
  size_t size, line, ways;
};
enum { most_caches = 16 };

/* The first cache of `level` whose type is `type`, or unified where `type` is 'D' (a unified cache holds data);
 * NULL if the OS reports none. */
static inline const struct cache *find_cache(const struct cache *c, unsigned count, unsigned level, char type) {
  for (unsigned i = 0; i < count; ++i)
    if (c[i].level == level && (c[i].type == type || (type == 'D' && c[i].type == 'U'))) return &c[i];
  return NULL;
}

#if defined(_WIN32)
static inline double now(void) {
  static double tick = 0;
  LARGE_INTEGER t;
  if (tick == 0) {
    QueryPerformanceFrequency(&t);
    tick = 1.0 / (double)t.QuadPart;
  }
  QueryPerformanceCounter(&t);
  return (double)t.QuadPart * tick;
}
static inline void place(void) {
  DWORD_PTR process, system;
  GetProcessAffinityMask(GetCurrentProcess(), &process, &system);
  int last = -1;
  for (int c = 0; c < (int)(8 * sizeof process); ++c)
    if (process >> c & 1) last = c;
  if (last >= 0) SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << last);
  Sleep(0); /* lets the scheduler move the thread before the first timing */
  printf("placement: pinned to logical CPU %d (SetThreadAffinityMask), running on %lu\n", last,
         GetCurrentProcessorNumber());
}
static inline size_t page_size(void) {
  SYSTEM_INFO s;
  GetSystemInfo(&s);
  return s.dwPageSize;
}
static inline unsigned char *map(size_t bytes, int huge, int *granted) {
  (void)huge;
  *granted = 0;
  unsigned char *p = VirtualAlloc(NULL, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
  if (p) memset(p, 1, bytes);
  return p;
}
static inline long peak_rss_kib(void) {
  PROCESS_MEMORY_COUNTERS c;
  return K32GetProcessMemoryInfo(GetCurrentProcess(), &c, sizeof c) ? (long)(c.PeakWorkingSetSize >> 10) : -1;
}
/* GetLogicalProcessorInformationEx's cache records: every one printed, those of this thread's processor kept. */
static inline unsigned os_caches(struct cache *out) {
  DWORD bytes = 0;
  GetLogicalProcessorInformationEx(RelationCache, NULL, &bytes);
  unsigned char *buffer = malloc(bytes);
  unsigned count = 0;
  if (!buffer ||
      !GetLogicalProcessorInformationEx(RelationCache, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buffer, &bytes)) {
    free(buffer);
    return 0;
  }
  PROCESSOR_NUMBER self;
  GetCurrentProcessorNumberEx(&self);
  static const char type_letter[] = {'U', 'I', 'D', 'T'};
  for (DWORD at = 0; at < bytes;) {
    PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX r = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buffer + at);
    const CACHE_RELATIONSHIP *c = &r->Cache;
    int mine = c->GroupMask.Group == self.Group && (c->GroupMask.Mask >> self.Number & 1);
    printf("os cache: GetLogicalProcessorInformationEx level %u type %c size %lu line %u associativity %u%s group %u "
           "mask %#llx%s\n",
           c->Level, c->Type <= CacheTrace ? type_letter[c->Type] : '?', c->CacheSize, c->LineSize, c->Associativity,
           c->Associativity == CACHE_FULLY_ASSOCIATIVE ? " (fully associative)" : "", c->GroupMask.Group,
           (unsigned long long)c->GroupMask.Mask, mine ? " (this thread's)" : "");
    if (mine && count < most_caches && c->Type <= CacheData) {
      struct cache k = {c->Level, type_letter[c->Type], c->CacheSize, c->LineSize,
                        c->Associativity == CACHE_FULLY_ASSOCIATIVE ? 0 : c->Associativity};
      out[count++] = k;
    }
    at += r->Size;
  }
  free(buffer);
  return count;
}
#elif defined(__APPLE__)
static inline double now(void) { return 1e-9 * (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static inline void place(void) {
  int failed = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  printf("placement: no affinity API on macOS; QOS_CLASS_USER_INTERACTIVE %s\n", failed ? "refused" : "set");
}
static inline size_t page_size(void) { return (size_t)sysconf(_SC_PAGESIZE); }
static inline unsigned char *map(size_t bytes, int huge, int *granted) {
  (void)huge;
  *granted = 0;
  void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
  if (p == MAP_FAILED) return NULL;
  memset(p, 1, bytes);
  return p;
}
static inline long peak_rss_kib(void) {
  struct rusage u;
  getrusage(RUSAGE_SELF, &u);
  return u.ru_maxrss >> 10; /* bytes on macOS */
}
static inline size_t sysctl_size(const char *name) {
  uint64_t v = 0;
  size_t len = sizeof v;
  if (sysctlbyname(name, &v, &len, NULL, 0) != 0) return 0;
  if (len == sizeof(uint32_t)) v = (uint32_t)v;
  printf("os cache: sysctl %s %llu\n", name, (unsigned long long)v);
  return (size_t)v;
}
/* The performance cores' caches (hw.perflevel0) where the system describes core types, else the single set of
 * keys. macOS reports sizes and the line, no associativity. */
static inline unsigned os_caches(struct cache *out) {
  static const struct {
    unsigned level;
    char type;
    const char *perflevel, *plain;
  } keys[] = {{1, 'D', "hw.perflevel0.l1dcachesize", "hw.l1dcachesize"},
              {1, 'I', "hw.perflevel0.l1icachesize", "hw.l1icachesize"},
              {2, 'U', "hw.perflevel0.l2cachesize", "hw.l2cachesize"},
              {3, 'U', "hw.perflevel0.l3cachesize", "hw.l3cachesize"}};
  size_t line = sysctl_size("hw.cachelinesize");
  unsigned count = 0;
  for (size_t i = 0; i < sizeof keys / sizeof *keys; ++i) {
    size_t size = sysctl_size(keys[i].perflevel);
    if (size == 0) size = sysctl_size(keys[i].plain);
    if (size) {
      struct cache k = {keys[i].level, keys[i].type, size, line, 0};
      out[count++] = k;
    }
  }
  return count;
}
#else
static inline double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
static inline void place(void) {
  cpu_set_t set;
  int last = -1;
  if (sched_getaffinity(0, sizeof set, &set) == 0)
    for (int c = 0; c < CPU_SETSIZE; ++c)
      if (CPU_ISSET(c, &set)) last = c;
  if (last >= 0) {
    CPU_ZERO(&set);
    CPU_SET(last, &set);
    sched_setaffinity(0, sizeof set, &set);
  }
  printf("placement: pinned to logical CPU %d (sched_setaffinity), running on %d\n", last, sched_getcpu());
}
static inline size_t page_size(void) { return (size_t)sysconf(_SC_PAGESIZE); }
/* huge = 1: transparent huge pages where the system grants them; huge = 0: base pages only, every page alike for
 * every layout. A huge page backs only a whole 2 MiB extent, aligned, that the advice covers, so the region is mapped,
 * advised and touched in whole aligned extents. *granted: the region's mapping holds huge pages. */
static inline unsigned char *map(size_t bytes, int huge, int *granted) {
  const size_t two_mib = (size_t)2 << 20, whole = (bytes + two_mib - 1) / two_mib * two_mib;
  unsigned char *p = mmap(NULL, whole + two_mib, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) return NULL;
  unsigned char *aligned = (unsigned char *)(((uintptr_t)p + two_mib - 1) & ~(uintptr_t)(two_mib - 1));
  madvise(aligned, whole, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
  memset(aligned, 1, whole);
  FILE *f = fopen("/proc/self/smaps", "r");
  char text[256];
  int mine = 0;
  long kib = 0;
  while (f && fgets(text, sizeof text, f)) {
    unsigned long start, end;
    if (sscanf(text, "%lx-%lx ", &start, &end) == 2)
      mine = start <= (uintptr_t)aligned && (uintptr_t)aligned < end;
    else if (mine && strncmp(text, "AnonHugePages:", 14) == 0)
      kib = strtol(text + 14, NULL, 10);
  }
  if (f) fclose(f);
  *granted = kib > 0;
  return aligned;
}
static inline long peak_rss_kib(void) {
  struct rusage u;
  getrusage(RUSAGE_SELF, &u);
  return u.ru_maxrss;
}
static inline size_t sysfs_value(int cpu, int index, const char *name, char *text, size_t room) {
  char path[128];
  snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cache/index%d/%s", cpu, index, name);
  FILE *f = fopen(path, "r");
  text[0] = 0;
  if (!f) return 0;
  if (!fgets(text, (int)room, f)) text[0] = 0;
  fclose(f);
  text[strcspn(text, "\n")] = 0;
  char *end = NULL;
  size_t v = strtoul(text, &end, 10);
  return end && *end == 'K' ? v << 10 : end && *end == 'M' ? v << 20 : v;
}
/* A device-tree property of one 32-bit cell (stored big-endian), or 0 where absent. */
static inline size_t dt_cell(const char *node, const char *name) {
  char path[512];
  unsigned char b[4];
  size_t v = 0;
  FILE *f = snprintf(path, sizeof path, "%s/%s", node, name) < (int)sizeof path ? fopen(path, "rb") : NULL;
  if (f && fread(b, 1, 4, f) == 4) v = (size_t)b[0] << 24 | (size_t)b[1] << 16 | (size_t)b[2] << 8 | b[3];
  if (f) fclose(f);
  return v;
}

/* The node, at most two levels under the device tree's root, whose phandle is `phandle`. */
static inline int dt_node_of(size_t phandle, char *node, size_t room) {
  static const char *const parents[] = {"/proc/device-tree", "/proc/device-tree/cpus", "/proc/device-tree/soc"};
  for (size_t i = 0; i < sizeof parents / sizeof *parents; ++i) {
    DIR *d = opendir(parents[i]);
    struct dirent *e;
    while (d && (e = readdir(d)))
      if (e->d_name[0] != '.' && snprintf(node, room, "%s/%s", parents[i], e->d_name) < (int)room) {
        if (dt_cell(node, "phandle") == phandle) {
          closedir(d);
          return 1;
        }
      }
    if (d) closedir(d);
  }
  return 0;
}

/* Where sysfs has no cache entries: the firmware's description in the device tree. The first CPU node with cache
 * properties gives the first level (d-cache-* and i-cache-*: size, sets, block size; ways = size / (sets x block)),
 * and its next-level-cache links the levels past it. A CPU node with no d-cache properties but a Zicbom block size
 * (riscv,cbom-block-size, the block the cache-management instructions act on) gives the line alone. */
static inline unsigned dt_caches(struct cache *out) {
  DIR *d = opendir("/proc/device-tree/cpus");
  struct dirent *e;
  char cpu[256] = "", node[256];
  while (d && (e = readdir(d)) && !cpu[0])
    if (strncmp(e->d_name, "cpu@", 4) == 0 &&
        snprintf(node, sizeof node, "/proc/device-tree/cpus/%s", e->d_name) < (int)sizeof node) {
      if (dt_cell(node, "d-cache-size") || dt_cell(node, "d-cache-block-size") ||
          dt_cell(node, "riscv,cbom-block-size"))
        memcpy(cpu, node, sizeof cpu);
    }
  if (d) closedir(d);
  if (!cpu[0]) {
    printf("os cache: device tree has no CPU node with cache properties\n");
    return 0;
  }
  unsigned count = 0;
  static const struct {
    char type;
    const char *size, *sets, *block, *line;
  } first[] = {{'D', "d-cache-size", "d-cache-sets", "d-cache-block-size", "d-cache-line-size"},
               {'I', "i-cache-size", "i-cache-sets", "i-cache-block-size", "i-cache-line-size"}};
  for (size_t i = 0; i < 2; ++i) {
    size_t size = dt_cell(cpu, first[i].size), sets = dt_cell(cpu, first[i].sets);
    size_t line = dt_cell(cpu, first[i].block) ? dt_cell(cpu, first[i].block) : dt_cell(cpu, first[i].line);
    if (!size && !line) continue;
    struct cache k = {1, first[i].type, size, line, sets && line ? size / (sets * line) : 0};
    printf("os cache: device tree %s level 1 type %c size %zu sets %zu block %zu (ways = size / (sets x block) %zu)\n",
           cpu, k.type, size, sets, line, k.ways);
    out[count++] = k;
  }
  size_t cbom = dt_cell(cpu, "riscv,cbom-block-size");
  if (cbom) printf("os cache: device tree %s riscv,cbom-block-size %zu\n", cpu, cbom);
  if (!find_cache(out, count, 1, 'D') && cbom) {
    struct cache k = {1, 'D', 0, cbom, 0};
    printf("os cache: first-level data line %zu from riscv,cbom-block-size (no d-cache properties)\n", cbom);
    out[count++] = k;
  }
  memcpy(node, cpu, sizeof node);
  for (unsigned level = 2, hops = 0; hops < 4 && count < most_caches; ++hops) {
    size_t next = dt_cell(node, "next-level-cache");
    char at[256];
    if (!next || !dt_node_of(next, at, sizeof at)) break;
    memcpy(node, at, sizeof node);
    level = dt_cell(node, "cache-level") ? (unsigned)dt_cell(node, "cache-level") : level;
    size_t size = dt_cell(node, "cache-size"), sets = dt_cell(node, "cache-sets");
    size_t line = dt_cell(node, "cache-block-size");
    if (!line) line = dt_cell(node, "cache-line-size");
    struct cache k = {level, 'U', size, line, sets && line ? size / (sets * line) : 0};
    printf("os cache: device tree %s level %u size %zu sets %zu block %zu (ways %zu)\n", node, level, size, sets, line,
           k.ways);
    out[count++] = k;
    ++level;
  }
  return count;
}

/* Every sysfs cache entry of the CPU this runs on, printed and kept. */
static inline unsigned os_caches(struct cache *out) {
  static const char *const names[] = {"level", "type", "size", "coherency_line_size", "ways_of_associativity",
                                      "number_of_sets", "shared_cpu_list"};
  int cpu = sched_getcpu();
  unsigned count = 0;
  char text[64];
  for (int i = 0; count < most_caches; ++i) {
    size_t level = sysfs_value(cpu, i, "level", text, sizeof text);
    if (!text[0]) break;
    printf("os cache: sysfs cpu%d/index%d", cpu, i);
    for (size_t n = 0; n < sizeof names / sizeof *names; ++n) {
      sysfs_value(cpu, i, names[n], text, sizeof text);
      printf(" %s %s", names[n], text[0] ? text : "-");
    }
    printf("\n");
    sysfs_value(cpu, i, "type", text, sizeof text);
    struct cache k = {(unsigned)level, text[0] == 'D' ? 'D' : text[0] == 'I' ? 'I' : 'U',
                      sysfs_value(cpu, i, "size", text, sizeof text),
                      sysfs_value(cpu, i, "coherency_line_size", text, sizeof text),
                      sysfs_value(cpu, i, "ways_of_associativity", text, sizeof text)};
    out[count++] = k;
  }
  if (count == 0) printf("os cache: sysfs has no cache entries for cpu%d\n", cpu);
  return count ? count : dt_caches(out);
}
#endif

#if defined(__linux__) && defined(__riscv)
/* rdcycle traps on kernels that keep the cycle CSR from user mode. Linux instead maps a perf cycles event to some
 * hardware counter and, once the event's page is mapped (sysctl kernel.perf_user_access 1, the default), lets the
 * thread read that counter: the page's `index` is the counter's number plus one. csrr takes its CSR as an immediate,
 * so the read dispatches over every counter number user mode may be granted (cycle, hpmcounter3-31; 1 is time and 2
 * instret). The count excludes kernel time. A context switch reprograms the counter, so a cycles_now bracket that
 * spans one is wrong: callers keep brackets short and take medians, or use cycles_total. */
struct cycle_counter {
  int fd;
  unsigned csr;           /* 0: cycle; n: hpmcounter<n> */
  uint64_t bracket_cost;  /* what a bracket around nothing reads, the median of 101 */
};
#define PROBE_CSR_CASE(n) \
  case n: __asm__ volatile("csrr %0, " #n " + 0xc00" : "=r"(v)); break;
static inline uint64_t cycles_now(const struct cycle_counter *c) {
  uint64_t v = 0;
  switch (c->csr) {
    PROBE_CSR_CASE(0) PROBE_CSR_CASE(3) PROBE_CSR_CASE(4) PROBE_CSR_CASE(5) PROBE_CSR_CASE(6) PROBE_CSR_CASE(7)
    PROBE_CSR_CASE(8) PROBE_CSR_CASE(9) PROBE_CSR_CASE(10) PROBE_CSR_CASE(11) PROBE_CSR_CASE(12) PROBE_CSR_CASE(13)
    PROBE_CSR_CASE(14) PROBE_CSR_CASE(15) PROBE_CSR_CASE(16) PROBE_CSR_CASE(17) PROBE_CSR_CASE(18) PROBE_CSR_CASE(19)
    PROBE_CSR_CASE(20) PROBE_CSR_CASE(21) PROBE_CSR_CASE(22) PROBE_CSR_CASE(23) PROBE_CSR_CASE(24) PROBE_CSR_CASE(25)
    PROBE_CSR_CASE(26) PROBE_CSR_CASE(27) PROBE_CSR_CASE(28) PROBE_CSR_CASE(29) PROBE_CSR_CASE(30) PROBE_CSR_CASE(31)
  }
  return v;
}
static inline uint64_t cycles_total(const struct cycle_counter *c) {
  uint64_t v = 0;
  if (read(c->fd, &v, sizeof v) != sizeof v) return 0;
  return v;
}
static inline int by_value(const void *a, const void *b) {
  uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
  return (x > y) - (x < y);
}
/* This thread's user-mode cycles event, read through the kernel alone (cycles_total). Exits when there is none. */
static inline struct cycle_counter cycles_open_kernel(void) {
  struct perf_event_attr a;
  memset(&a, 0, sizeof a);
  a.size = sizeof a;
  a.type = PERF_TYPE_HARDWARE;
  a.config = PERF_COUNT_HW_CPU_CYCLES;
  a.exclude_kernel = 1;
  a.exclude_hv = 1;
  struct cycle_counter c = {(int)syscall(SYS_perf_event_open, &a, 0, -1, -1, 0), 0, 0};
  if (c.fd < 0) {
    perror("cycles: perf_event_open");
    exit(1);
  }
  return c;
}
/* The same event, also read without a system call (cycles_now). Exits when the kernel grants no user read: every
 * probe that asks needs it. Only the thread that opened the event reads it (a second thread of the process reading
 * its own event is not promised the same counter), so threaded probes use cycles_open_kernel. */
static inline struct cycle_counter cycles_open(void) {
  struct cycle_counter c = cycles_open_kernel();
  struct perf_event_mmap_page *page =
      c.fd < 0 ? MAP_FAILED : mmap(NULL, page_size(), PROT_READ, MAP_SHARED, c.fd, 0);
  if (page == MAP_FAILED || !page->cap_user_rdpmc || page->index == 0 || page->index > 32 || page->index == 2 ||
      page->index == 3) {
    fprintf(stderr, "cycles: no user-readable cycle counter (perf_event_open, kernel.perf_user_access)\n");
    exit(1);
  }
  c.csr = page->index - 1;
  uint64_t empty[101];
  for (int i = 0; i < 101; ++i) {
    uint64_t t0 = cycles_now(&c);
    empty[i] = cycles_now(&c) - t0;
  }
  qsort(empty, 101, sizeof *empty, by_value);
  c.bracket_cost = empty[50];
  return c;
}
static inline long vlenb(void) {
  long b;
  __asm__ volatile("csrr %0, vlenb" : "=r"(b));
  return b;
}
/* The value of field `key` in /proc/cpuinfo's record for logical CPU `cpu`, or "?". */
static inline void cpu_field(int cpu, const char *key, char *out, size_t room) {
  FILE *f = fopen("/proc/cpuinfo", "r");
  char text[512];
  int current = -1;
  size_t k = strlen(key);
  snprintf(out, room, "?");
  while (f && fgets(text, sizeof text, f)) {
    if (sscanf(text, "processor : %d", &current) == 1) continue;
    char *colon = strchr(text, ':');
    if (current == cpu && colon && strncmp(text, key, k) == 0 && (text[k] == ' ' || text[k] == '\t')) {
      colon += 1 + strspn(colon + 1, " \t");
      colon[strcspn(colon, "\n")] = 0;
      snprintf(out, room, "%s", colon);
      break;
    }
  }
  if (f) fclose(f);
}
static inline int pin(int cpu) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  return sched_setaffinity(0, sizeof set, &set);
}
/* The vendor local-memory device of the SpacemiT K3 (/dev/tcm): equal blocks, block b at file offset b x block size,
 * each with its physical range and the CPUs its device-tree node names; ioctl numbers as the vendor driver defines
 * them. The mapping takes the process's default page attributes, so the platform's memory attributes for that
 * physical range decide whether caches hold it. */
struct local_block {
  uint64_t phys, size, cpus;
};
struct tcm_info {
  void *base;
  size_t block_size, block_num;
};
struct tcm_block_info {
  uint32_t block_id, reserved;
  uint64_t phys, size, cpu_affinity_mask;
};
#define TCM_INFO_GET _IOR('c', 7, int)
#define TCM_BLOCK_INFO_GET _IOWR('c', 9, int)
enum { most_local_blocks = 64 };
/* The device's blocks, printed as "local memory:" lines; 0 where there is no such device. */
static inline unsigned local_blocks(struct local_block *out) {
  int fd = open("/dev/tcm", O_RDWR);
  struct tcm_info info;
  unsigned count = 0;
  if (fd < 0 || ioctl(fd, TCM_INFO_GET, &info) != 0) {
    printf("local memory: none (/dev/tcm absent or refuses its ioctl)\n");
    if (fd >= 0) close(fd);
    return 0;
  }
  for (uint32_t b = 0; b < info.block_num && count < most_local_blocks; ++b) {
    struct tcm_block_info i = {.block_id = b};
    if (ioctl(fd, TCM_BLOCK_INFO_GET, &i) != 0) break;
    out[count++] = (struct local_block){i.phys, i.size, i.cpu_affinity_mask};
    printf("local memory: /dev/tcm block %u phys %#llx size %#llx cpus %#llx\n", b, (unsigned long long)i.phys,
           (unsigned long long)i.size, (unsigned long long)i.cpu_affinity_mask);
  }
  close(fd);
  return count;
}
/* Block `block` of the local-memory device, mapped shared; NULL on failure. */
static inline unsigned char *map_local(unsigned block, size_t *bytes) {
  int fd = open("/dev/tcm", O_RDWR);
  struct tcm_info info;
  if (fd < 0 || ioctl(fd, TCM_INFO_GET, &info) != 0 || block >= info.block_num) {
    if (fd >= 0) close(fd);
    return NULL;
  }
  void *p = mmap(NULL, info.block_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)(block * info.block_size));
  close(fd);
  *bytes = info.block_size;
  return p == MAP_FAILED ? NULL : p;
}
#endif

static inline double clock_granularity(void) {
  double least = 1;
  for (int seen = 0; seen < 64; ++seen) {
    double a = now(), b;
    while ((b = now()) == a) {}
    if (b - a < least) least = b - a;
  }
  return least;
}


#endif
