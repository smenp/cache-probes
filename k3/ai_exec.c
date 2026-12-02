/* ai_exec PATH [ARG...]: runs PATH on the SpacemiT K3's AI cores (its A100 vector cores), as any user.
 *
 * The K3's vendor kernel starts every process on the general-purpose cores and refuses CPU affinity to the AI cores.
 * A task moves there, one way and without privileges, when its pid is written to /proc/set_ai_thread; its children
 * inherit the placement, and affinity then works among the AI cores alone. The vendor kernel's contract is that the
 * task has not yet used the vector unit when it moves (its vector state was sized and saved on a core of another
 * vector length; the kernel only warns when it has). So this program runs no vector instruction before the move: it
 * calls no C library (whose start-up and string functions may use the vector unit), writes its own pid, and execve's
 * PATH, which starts with fresh vector state on an AI core. When the write fails (no such interface: not the vendor
 * kernel) PATH is not run.
 *
 * Build: cc -O2 -march=rv64gc -static -nostdlib -ffreestanding -fno-builtin -fno-stack-protector -fno-pie -no-pie.
 * Exit status: PATH's; 2 for a usage error; 126 when the move fails; 127 when PATH cannot be executed (PATH is a
 * path, not a name looked up in $PATH: `ai_exec /usr/bin/env NAME ...` looks one up after the move). */

/* Linux's generic system call numbers, which riscv64 uses. */
enum { sys_openat = 56, sys_close = 57, sys_write = 64, sys_exit = 93, sys_getpid = 172, sys_execve = 221 };
enum { at_fdcwd = -100, o_wronly = 1 };

static long syscall4(long number, long a, long b, long c, long d) {
  register long a0 __asm__("a0") = a, a1 __asm__("a1") = b, a2 __asm__("a2") = c, a3 __asm__("a3") = d;
  register long a7 __asm__("a7") = number;
  __asm__ volatile("ecall" : "+r"(a0) : "r"(a1), "r"(a2), "r"(a3), "r"(a7) : "memory");
  return a0;
}

static void say(const char *s) {
  long n = 0;
  while (s[n]) ++n;
  syscall4(sys_write, 2, (long)s, n, 0);
}

static __attribute__((noreturn)) void leave(long status) {
  for (;;) syscall4(sys_exit, status, 0, 0, 0);
}

/* The kernel enters with sp at argc, then argv's pointers and a null, then envp's. gp is set before any C runs,
 * since the linker may relax accesses to globals to gp-relative ones. */
__asm__(".text\n.globl _start\n_start:\n.option push\n.option norelax\n  la gp, __global_pointer$\n.option pop\n"
        "  mv a0, sp\n  andi sp, sp, -16\n  call start\n");

__attribute__((noreturn, used)) void start(long *sp) {
  long argc = sp[0];
  char **argv = (char **)(sp + 1), **envp = argv + argc + 1;
  if (argc < 2) {
    say("usage: ai_exec PATH [ARG...]\n");
    leave(2);
  }
  char digits[24]; /* the pid in decimal, in one write: the interface reads one pid a write */
  int at = sizeof digits;
  long pid = syscall4(sys_getpid, 0, 0, 0, 0);
  do digits[--at] = (char)('0' + pid % 10);
  while (pid /= 10);
  long fd = syscall4(sys_openat, at_fdcwd, (long)"/proc/set_ai_thread", o_wronly, 0);
  long length = (long)sizeof digits - at;
  if (fd < 0 || syscall4(sys_write, fd, (long)(digits + at), length, 0) != length) {
    say("ai_exec: writing the pid to /proc/set_ai_thread failed: not moved, nothing run\n");
    leave(126);
  }
  syscall4(sys_close, fd, 0, 0, 0);
  syscall4(sys_execve, (long)argv[1], (long)(argv + 1), (long)envp, 0);
  say("ai_exec: cannot execute ");
  say(argv[1]);
  say("\n");
  leave(127);
}
