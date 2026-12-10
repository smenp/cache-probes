// Pair-store forms on AArch64, L1-resident: two vectors stored interleaved
// as one segment store (st2) against two zips and two plain stores (zip1,
// zip2, stp/st1), f32 and f64, NEON and, where the CPU has it, SVE. Two loop
// shapes per form: `copy` loads both parts from arrays and stores the pair
// (a kernel's last step), `reg` stores pairs of vectors held in registers,
// each advanced by one add a trip, so the store form is the loop's work.
// Rounds interleave the forms (A B A B ...) so drift and frequency moves
// fall on both; each line prints the median ns a pair store and B/A.
//
// Build: cc -O2 -march=armv8-a st2_bench.c -o st2_bench   (NEON only)
//        cc -O2 -march=armv8.2-a+sve st2_bench.c -o st2_bench_sve -DWITH_SVE
// Run:   ./st2_bench [rounds]
#include <arm_neon.h>
#if WITH_SVE
#include <arm_sve.h>
#include <sys/auxv.h>
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Values a pass: 2 KiB of each part in f32, so both inputs and the output
// (16 KiB in all) stay in any AArch64 L1 data cache.
#define VALUES 512

static float  in_f32[2][VALUES] __attribute__((aligned(64)));
static float  out_f32[2 * VALUES] __attribute__((aligned(64)));
static double in_f64[2][VALUES / 2] __attribute__((aligned(64)));
static double out_f64[VALUES] __attribute__((aligned(64)));

static double now_ns(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return 1e9 * (double)t.tv_sec + (double)t.tv_nsec;
}

// Each kernel makes `reps` passes over VALUES values: VALUES / lanes pair
// stores a pass. noinline and an empty asm on the output keep every pass.
#define KEEP(p) __asm__ volatile("" ::"r"(p) : "memory")
// LLVM folds zip1, zip2 and two adjacent stores back into st2; an empty asm that takes both zips' results in
// vector registers keeps the zip form, at no instruction.
#define PIN2(x, y) __asm__("" : "+w"(x), "+w"(y))

__attribute__((noinline)) static void copy_st2_f32(long reps) {
  for (long r = 0; r < reps; ++r) {
    for (int i = 0; i < VALUES; i += 4) {
      float32x4x2_t v = {{vld1q_f32(in_f32[0] + i), vld1q_f32(in_f32[1] + i)}};
      vst2q_f32(out_f32 + 2 * i, v);
    }
    KEEP(out_f32);
  }
}
__attribute__((noinline)) static void copy_zip_f32(long reps) {
  for (long r = 0; r < reps; ++r) {
    for (int i = 0; i < VALUES; i += 4) {
      float32x4_t a = vld1q_f32(in_f32[0] + i), b = vld1q_f32(in_f32[1] + i);
      float32x4_t lo = vzip1q_f32(a, b), hi = vzip2q_f32(a, b);
      PIN2(lo, hi);
      vst1q_f32(out_f32 + 2 * i, lo);
      vst1q_f32(out_f32 + 2 * i + 4, hi);
    }
    KEEP(out_f32);
  }
}
__attribute__((noinline)) static void copy_st2_f64(long reps) {
  for (long r = 0; r < reps; ++r) {
    for (int i = 0; i < VALUES / 2; i += 2) {
      float64x2x2_t v = {{vld1q_f64(in_f64[0] + i), vld1q_f64(in_f64[1] + i)}};
      vst2q_f64(out_f64 + 2 * i, v);
    }
    KEEP(out_f64);
  }
}
__attribute__((noinline)) static void copy_zip_f64(long reps) {
  for (long r = 0; r < reps; ++r) {
    for (int i = 0; i < VALUES / 2; i += 2) {
      float64x2_t a = vld1q_f64(in_f64[0] + i), b = vld1q_f64(in_f64[1] + i);
      float64x2_t lo = vzip1q_f64(a, b), hi = vzip2q_f64(a, b);
      PIN2(lo, hi);
      vst1q_f64(out_f64 + 2 * i, lo);
      vst1q_f64(out_f64 + 2 * i + 2, hi);
    }
    KEEP(out_f64);
  }
}

// Register forms: four independent pairs, named so they stay in registers,
// each advanced by one add a trip so the stores carry no chain.
#define REG_KERNEL(NAME, VT, DUP, ADD, SUB, LANES, OUT, STORE)                                      \
  __attribute__((noinline)) static void NAME(long reps) {                                         \
    VT a0 = DUP(0), a1 = DUP(1), a2 = DUP(2), a3 = DUP(3);                                         \
    VT b0 = DUP(-0.5), b1 = DUP(-1), b2 = DUP(-2), b3 = DUP(-3);                                   \
    const VT step = DUP(1);                                                                        \
    for (long r = 0; r < reps; ++r) {                                                              \
      for (int i = 0; i < (int)(sizeof OUT / sizeof OUT[0]) / 2; i += 4 * LANES) {                  \
        a0 = ADD(a0, step), b0 = SUB(b0, step), a1 = ADD(a1, step), b1 = SUB(b1, step);            \
        a2 = ADD(a2, step), b2 = SUB(b2, step), a3 = ADD(a3, step), b3 = SUB(b3, step);            \
        STORE(OUT + 2 * i, a0, b0);                                                                \
        STORE(OUT + 2 * (i + LANES), a1, b1);                                                      \
        STORE(OUT + 2 * (i + 2 * LANES), a2, b2);                                                  \
        STORE(OUT + 2 * (i + 3 * LANES), a3, b3);                                                  \
      }                                                                                            \
      KEEP(OUT);                                                                                   \
    }                                                                                              \
  }
#define ST2_F32(p, a, b) vst2q_f32(p, ((float32x4x2_t){{a, b}}))
#define ZIP_F32(p, a, b) do { float32x4_t lo = vzip1q_f32(a, b), hi = vzip2q_f32(a, b); PIN2(lo, hi); vst1q_f32(p, lo); vst1q_f32((p) + 4, hi); } while (0)
#define ST2_F64(p, a, b) vst2q_f64(p, ((float64x2x2_t){{a, b}}))
#define ZIP_F64(p, a, b) do { float64x2_t lo = vzip1q_f64(a, b), hi = vzip2q_f64(a, b); PIN2(lo, hi); vst1q_f64(p, lo); vst1q_f64((p) + 2, hi); } while (0)
REG_KERNEL(reg_st2_f32, float32x4_t, vdupq_n_f32, vaddq_f32, vsubq_f32, 4, out_f32, ST2_F32)
REG_KERNEL(reg_zip_f32, float32x4_t, vdupq_n_f32, vaddq_f32, vsubq_f32, 4, out_f32, ZIP_F32)
REG_KERNEL(reg_st2_f64, float64x2_t, vdupq_n_f64, vaddq_f64, vsubq_f64, 2, out_f64, ST2_F64)
REG_KERNEL(reg_zip_f64, float64x2_t, vdupq_n_f64, vaddq_f64, vsubq_f64, 2, out_f64, ZIP_F64)

#if WITH_SVE
// SVE at the run's vector length: the pair store by svst2 against svzip1,
// svzip2 and two svst1 (the lanes a vector holds read from svcntw / svcntd).
__attribute__((noinline)) static void copy_st2_sve_f32(long reps) {
  const svbool_t all = svptrue_b32();
  const int      L   = (int)svcntw();
  for (long r = 0; r < reps; ++r) {
    for (int i = 0; i + L <= VALUES; i += L)
      svst2_f32(all, out_f32 + 2 * i, svcreate2_f32(svld1_f32(all, in_f32[0] + i), svld1_f32(all, in_f32[1] + i)));
    KEEP(out_f32);
  }
}
__attribute__((noinline)) static void copy_zip_sve_f32(long reps) {
  const svbool_t all = svptrue_b32();
  const int      L   = (int)svcntw();
  for (long r = 0; r < reps; ++r) {
    for (int i = 0; i + L <= VALUES; i += L) {
      const svfloat32_t a = svld1_f32(all, in_f32[0] + i), b = svld1_f32(all, in_f32[1] + i);
      svfloat32_t lo = svzip1_f32(a, b), hi = svzip2_f32(a, b);
      PIN2(lo, hi);
      svst1_f32(all, out_f32 + 2 * i, lo);
      svst1_f32(all, out_f32 + 2 * i + L, hi);
    }
    KEEP(out_f32);
  }
}
__attribute__((noinline)) static void copy_st2_sve_f64(long reps) {
  const svbool_t all = svptrue_b64();
  const int      L   = (int)svcntd();
  for (long r = 0; r < reps; ++r) {
    for (int i = 0; i + L <= VALUES / 2; i += L)
      svst2_f64(all, out_f64 + 2 * i, svcreate2_f64(svld1_f64(all, in_f64[0] + i), svld1_f64(all, in_f64[1] + i)));
    KEEP(out_f64);
  }
}
__attribute__((noinline)) static void copy_zip_sve_f64(long reps) {
  const svbool_t all = svptrue_b64();
  const int      L   = (int)svcntd();
  for (long r = 0; r < reps; ++r) {
    for (int i = 0; i + L <= VALUES / 2; i += L) {
      const svfloat64_t a = svld1_f64(all, in_f64[0] + i), b = svld1_f64(all, in_f64[1] + i);
      svfloat64_t lo = svzip1_f64(a, b), hi = svzip2_f64(a, b);
      PIN2(lo, hi);
      svst1_f64(all, out_f64 + 2 * i, lo);
      svst1_f64(all, out_f64 + 2 * i + L, hi);
    }
    KEEP(out_f64);
  }
}
#endif

typedef void (*kernel)(long);
struct pair {
  const char *name;
  kernel      st2, zip;
  int         stores_a_pass; // pair stores a pass over VALUES values
};

static int cmp(const void *a, const void *b) {
  const double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

// Seconds of one timed call: long enough that the clock's resolution and the
// call's overhead are below 0.1 % of it.
#define TARGET_NS 5e6

static void run(const struct pair *p, int rounds) {
  long reps = 1;
  for (;;) { // calibrate on the st2 form
    const double t0 = now_ns();
    p->st2(reps);
    if (now_ns() - t0 > TARGET_NS) break;
    reps *= 2;
  }
  double *a = malloc(sizeof(double) * rounds), *b = malloc(sizeof(double) * rounds), *q = malloc(sizeof(double) * rounds);
  const double stores = (double)reps * p->stores_a_pass;
  for (int k = 0; k < rounds; ++k) {
    double t0 = now_ns();
    p->st2(reps);
    double t1 = now_ns();
    p->zip(reps);
    double t2 = now_ns();
    a[k] = (t1 - t0) / stores, b[k] = (t2 - t1) / stores, q[k] = b[k] / a[k];
  }
  qsort(a, rounds, sizeof(double), cmp), qsort(b, rounds, sizeof(double), cmp), qsort(q, rounds, sizeof(double), cmp);
  printf("%-12s st2 %.4f ns  zip %.4f ns  zip/st2 %.3f (q1 %.3f q3 %.3f)  rounds %d reps %ld\n", p->name, a[rounds / 2],
         b[rounds / 2], q[rounds / 2], q[rounds / 4], q[3 * rounds / 4], rounds, reps);
  free(a), free(b), free(q);
}

int main(int argc, char **argv) {
  const int rounds = argc > 1 ? atoi(argv[1]) : 31;
  for (int i = 0; i < VALUES; ++i) in_f32[0][i] = (float)i, in_f32[1][i] = (float)-i;
  for (int i = 0; i < VALUES / 2; ++i) in_f64[0][i] = i, in_f64[1][i] = -i;
  const struct pair pairs[] = {
      {"copy_f32", copy_st2_f32, copy_zip_f32, VALUES / 4},
      {"copy_f64", copy_st2_f64, copy_zip_f64, VALUES / 4},
      {"reg_f32", reg_st2_f32, reg_zip_f32, VALUES / 4},
      {"reg_f64", reg_st2_f64, reg_zip_f64, VALUES / 4},
  };
  for (size_t i = 0; i < sizeof pairs / sizeof pairs[0]; ++i) run(&pairs[i], rounds);
#if WITH_SVE
  if (getauxval(AT_HWCAP) & HWCAP_SVE) {
    const int lw = (int)svcntw(), ld = (int)svcntd();
    const struct pair sve[] = {
        {"sve_copy_f32", copy_st2_sve_f32, copy_zip_sve_f32, VALUES / lw},
        {"sve_copy_f64", copy_st2_sve_f64, copy_zip_sve_f64, VALUES / 2 / ld},
    };
    printf("sve vector bytes %d\n", 4 * lw);
    for (size_t i = 0; i < sizeof sve / sizeof sve[0]; ++i) run(&sve[i], rounds);
  } else {
    printf("sve absent\n");
  }
#endif
  return 0;
}
