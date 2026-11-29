/* hwc.c: K3 memory-system probes (k3_hwchar Part A). One role per process; pin with taskset.
 *   hwc now                                   CLOCK_MONOTONIC ns (for EPOCH alignment)
 *   hwc lat KB [ms]                           random pointer chase over KB, ns/load
 *   hwc bw read|write|copy|rstride MB secs [stride]   stream, GB/s (rstride: one 8 B load per `stride` bytes)
 *   hwc burst MB on_us off_us secs            read stream in bursts, busy-wait (no memory) between
 *   hwc work KIND KB secs                     fixed-work victim, per-unit times (KIND l2read | ime | chase)
 *   hwc tcm info                              TCM_INFO_GET / TCM_BLOCK_INFO_GET (read-only ioctls)
 *   hwc tcm probe BLOCK                       child: mmap one block, 1 load, 1 store (fault check)
 *   hwc tcm lat|bw|wbw|ime|amo BLOCK [KB]     measurements on one mapped TCM block
 * Env EPOCH=<monotonic ns>: spin until then before measuring (aligns co-running processes). */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <riscv_vector.h>
#include <sched.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

__asm__(".macro k3_vmadot_s8 vd, vs1, vs2\n"
        " .word (0x2b | (\\vd<<7) | (3<<12) | (\\vs1<<15) | (\\vs2<<20) | (0x71<<25))\n"
        ".endm\n"
        ".irp n,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n"
        " .set v\\n, \\n\n"
        ".endr\n");
#define VMADOT(c, a, b) __asm__ volatile("k3_vmadot_s8 %0, %1, %2" : "+vr"(c) : "vr"(a), "vr"(b))

static inline uint64_t now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + t.tv_nsec;
}
static void wait_epoch(void)
{
    const char *e = getenv("EPOCH");
    if (!e) return;
    uint64_t t = strtoull(e, 0, 10);
    while (now_ns() < t) {
    }
}
static void *big(size_t n)
{
    void *p = aligned_alloc(4096, (n + 4095) & ~(size_t)4095);
    memset(p, 1, n);
    return p;
}
static volatile uint64_t g_sink;

/* ---------------------------------------------------------------- pointer chase */
static void chase_build(uint64_t *buf, size_t bytes)
{
    size_t n = bytes / 64;              /* one pointer per 64 B line */
    size_t *perm = malloc(n * sizeof(size_t));
    for (size_t i = 0; i < n; i++) perm[i] = i;
    uint64_t s = 88172645463325252ull;
    for (size_t i = n - 1; i > 0; i--) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        size_t j = s % (i + 1), t = perm[i]; perm[i] = perm[j]; perm[j] = t;
    }
    for (size_t i = 0; i < n; i++) buf[perm[i] * 8] = (uint64_t)&buf[perm[(i + 1) % n] * 8];
    free(perm);
}
static double chase_run(uint64_t *buf, uint64_t ms)
{
    uint64_t *p = (uint64_t *)buf[0];
    for (int i = 0; i < 100000; i++) p = (uint64_t *)*p;      /* warm */
    uint64_t n = 0, t0 = now_ns(), t1;
    do {
        for (int i = 0; i < 4096; i++) p = (uint64_t *)*p;
        n += 4096;
        t1 = now_ns();
    } while (t1 - t0 < ms * 1000000ull);
    g_sink = (uint64_t)p;
    return (double)(t1 - t0) / n;
}

/* ---------------------------------------------------------------- streams */
static uint64_t rd(const int8_t *p, size_t n)
{
    size_t vl = __riscv_vsetvlmax_e8m8();
    vint8m8_t acc = __riscv_vmv_v_x_i8m8(0, vl);
    for (size_t i = 0; i + vl <= n; i += vl) acc = __riscv_vxor_vv_i8m8(acc, __riscv_vle8_v_i8m8(p + i, vl), vl);
    return (uint64_t)__riscv_vmv_x_s_i8m8_i8(acc);
}
/* 4 independent loads in flight (the in-order A100 stalls at the first use of a load result) */
static uint64_t rd4(const int8_t *p, size_t n)
{
    size_t vl = __riscv_vsetvlmax_e8m2();
    vint8m2_t a0 = __riscv_vmv_v_x_i8m2(0, vl), a1 = a0, a2 = a0, a3 = a0;
    for (size_t i = 0; i + 4 * vl <= n; i += 4 * vl) {
        vint8m2_t x0 = __riscv_vle8_v_i8m2(p + i, vl), x1 = __riscv_vle8_v_i8m2(p + i + vl, vl);
        vint8m2_t x2 = __riscv_vle8_v_i8m2(p + i + 2 * vl, vl), x3 = __riscv_vle8_v_i8m2(p + i + 3 * vl, vl);
        a0 = __riscv_vxor_vv_i8m2(a0, x0, vl); a1 = __riscv_vxor_vv_i8m2(a1, x1, vl);
        a2 = __riscv_vxor_vv_i8m2(a2, x2, vl); a3 = __riscv_vxor_vv_i8m2(a3, x3, vl);
    }
    a0 = __riscv_vxor_vv_i8m2(__riscv_vxor_vv_i8m2(a0, a1, vl), __riscv_vxor_vv_i8m2(a2, a3, vl), vl);
    return (uint64_t)__riscv_vmv_x_s_i8m2_i8(a0);
}
static void wr(int8_t *p, size_t n)
{
    size_t vl = __riscv_vsetvlmax_e8m8();
    vint8m8_t v = __riscv_vmv_v_x_i8m8(3, vl);
    for (size_t i = 0; i + vl <= n; i += vl) __riscv_vse8_v_i8m8(p + i, v, vl);
}
static void cp(int8_t *d, const int8_t *s, size_t n)
{
    size_t vl = __riscv_vsetvlmax_e8m8();
    for (size_t i = 0; i + vl <= n; i += vl) __riscv_vse8_v_i8m8(d + i, __riscv_vle8_v_i8m8(s + i, vl), vl);
}
static uint64_t rstride(const int8_t *p, size_t n, size_t st)
{
    uint64_t a = 0;
    for (size_t i = 0; i + 8 * st <= n; i += 8 * st) {
        a += *(const uint64_t *)(p + i) + *(const uint64_t *)(p + i + st) + *(const uint64_t *)(p + i + 2 * st) +
             *(const uint64_t *)(p + i + 3 * st) + *(const uint64_t *)(p + i + 4 * st) + *(const uint64_t *)(p + i + 5 * st) +
             *(const uint64_t *)(p + i + 6 * st) + *(const uint64_t *)(p + i + 7 * st);
    }
    return a;
}

/* ---------------------------------------------------------------- IME loop */
static size_t g_vlenb;
/* `slabs` iterations of 2 A + 4 B operand loads and 8 vmadots, operands from p (wrapping at n bytes) */
static uint64_t ime_loop(const int8_t *base, size_t n, size_t slabs)
{
    const size_t vb = g_vlenb, step = 6 * vb;
    __asm__ volatile("vsetvli zero, %0, e8, m1, ta, ma" ::"r"(vb));
    size_t vl32 = __riscv_vsetvlmax_e32m2();
    vint32m2_t c00 = __riscv_vmv_v_x_i32m2(0, vl32), c01 = c00, c02 = c00, c03 = c00, c10 = c00, c11 = c00, c12 = c00, c13 = c00;
    __asm__ volatile("vsetvli zero, %0, e8, m1, ta, ma" ::"r"(vb));
    size_t off = 0;
    for (size_t s = 0; s < slabs; s++) {
        const int8_t *p = base + off;
        vint8m1_t a0 = __riscv_vle8_v_i8m1(p, vb), a1 = __riscv_vle8_v_i8m1(p + vb, vb);
        vint8m1_t b0 = __riscv_vle8_v_i8m1(p + 2 * vb, vb), b1 = __riscv_vle8_v_i8m1(p + 3 * vb, vb);
        VMADOT(c00, a0, b0); VMADOT(c10, a1, b0); VMADOT(c01, a0, b1); VMADOT(c11, a1, b1);
        vint8m1_t b2 = __riscv_vle8_v_i8m1(p + 4 * vb, vb), b3 = __riscv_vle8_v_i8m1(p + 5 * vb, vb);
        VMADOT(c02, a0, b2); VMADOT(c12, a1, b2); VMADOT(c03, a0, b3); VMADOT(c13, a1, b3);
        off += step;
        if (off + step > n) off = 0;
    }
    vl32 = __riscv_vsetvlmax_e32m2();
    vint32m2_t s = __riscv_vadd_vv_i32m2(__riscv_vadd_vv_i32m2(__riscv_vadd_vv_i32m2(c00, c01, vl32), __riscv_vadd_vv_i32m2(c02, c03, vl32), vl32),
                                         __riscv_vadd_vv_i32m2(__riscv_vadd_vv_i32m2(c10, c11, vl32), __riscv_vadd_vv_i32m2(c12, c13, vl32), vl32), vl32);
    return (uint64_t)__riscv_vmv_x_s_i32m2_i32(s);
}
static double mac_per_vmadot(void) { return g_vlenb == 128 ? 8 * 8 * 16 : g_vlenb == 32 ? 4 * 4 * 8 : 0; }

/* ime rate over buffer p of n bytes for ms; returns MAC/ns, *gbps = operand bytes/ns */
static double ime_rate(const int8_t *p, size_t n, uint64_t ms, double *gbps)
{
    const size_t slabs = (n / (6 * g_vlenb)) ? (n / (6 * g_vlenb)) : 1;
    ime_loop(p, n, slabs);
    uint64_t it = 0, t0 = now_ns(), t1;
    do { g_sink += ime_loop(p, n, slabs); it += slabs; t1 = now_ns(); } while (t1 - t0 < ms * 1000000ull);
    double dt = (double)(t1 - t0);
    if (gbps) *gbps = it * 6.0 * g_vlenb / dt;
    return it * 8.0 * mac_per_vmadot() / dt;
}

static int cmpd(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return x < y ? -1 : x > y; }

/* ---------------------------------------------------------------- TCM */
#define TCM_INFO_GET _IOR('c', 7, int)
#define TCM_BLOCK_INFO_GET _IOWR('c', 9, int)
typedef struct { void *base; size_t block_size, block_num; } tcm_info_t;
typedef struct { uint32_t block_id, reserved; uint64_t phys, size, cpu_affinity_mask; } tcm_block_info_t;

static int8_t *tcm_map(int blk, size_t *bs)
{
    int fd = open("/dev/tcm", O_RDWR | O_SYNC);
    if (fd < 0) { perror("open /dev/tcm"); exit(2); }
    tcm_info_t in;
    if (ioctl(fd, TCM_INFO_GET, &in)) { perror("TCM_INFO_GET"); exit(2); }
    *bs = in.block_size;
    void *p = mmap(NULL, in.block_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)blk * in.block_size);
    if (p == MAP_FAILED) { perror("mmap tcm"); exit(2); }
    return p;
}

/* env CPU=N: run the probe on a fresh thread placed on N before it executes any vector instruction (a thread whose
 * vector state is live cannot become an A100 "AI thread": the kernel warns and the thread later faults). A100 cores
 * (8-15) first register the thread through /proc/set_ai_thread, as ModelBlaster's mb_place_current_thread does.
 * Scalar code only here: no libc string / formatting calls (they may use RVV). */
#include <pthread.h>
#include <sys/syscall.h>
static int g_cpu = -1;
__attribute__((optimize("no-tree-vectorize"))) static int place_scalar(int c)
{
    if (c >= 8) {
        char b[24];
        long tid = syscall(SYS_gettid);
        int n = 0;
        char t[24];
        do { t[n++] = (char)('0' + tid % 10); tid /= 10; } while (tid);
        for (int i = 0; i < n; i++) b[i] = t[n - 1 - i];
        b[n++] = '\n';
        int fd = (int)syscall(SYS_openat, AT_FDCWD, "/proc/set_ai_thread", O_WRONLY, 0);
        if (fd < 0) return 1;
        if (syscall(SYS_write, fd, b, n) != n) return 2;
        syscall(SYS_close, fd);
    }
    volatile unsigned long m[16];
    for (int i = 0; i < 16; i++) m[i] = 0;
    m[c / 64] = 1ul << (c % 64);
    if (syscall(SYS_sched_setaffinity, 0, sizeof m, (void *)m)) return 3;
    return 0;
}
static int real_main(int argc, char **argv);
typedef struct { int argc; char **argv; int rc; } targ;
static void *thr(void *p)
{
    targ *a = p;
    int r = place_scalar(g_cpu);
    if (r) { a->rc = 10 + r; return NULL; }
    sched_yield();
    if (sched_getcpu() != g_cpu) { a->rc = 20; return NULL; }
    a->rc = real_main(a->argc, a->argv);
    return NULL;
}


/* ---------------------------------------------------------------- AI DMA (spacemit-com/linux-6.18 k3-br-v1.0.y
 * drivers/dma/ai_dma.h, ai_dma_dev.c): request ring = mmap(/dev/aidma_list), buffers = mmap(/dev/ai_dma) (kmalloc,
 * physically contiguous), kick = store of the MSI data word to the mmap'd IMSIC page of /dev/dma_msi. */
typedef struct {
    size_t k_size, m_size, kr_size, mr_size;
    _Bool pack, transpose;
    unsigned int pad_value;
    int ele_size;                 /* enum aipack_element: 0 = 4 bit, 1 = 8 bit, 2 = 16 bit */
} aid_pack_t;
typedef struct {
    void *src, *dst;
    int pid;
    _Bool is_sgdg;
    size_t size;
    aid_pack_t ai;
} aid_param_t;
typedef struct {
    aid_param_t p;
    volatile unsigned int status;  /* 0 FREE 1 SUBMIT 2 PROCESS 3 DONE */
} __attribute__((aligned(64))) aid_req_t;
_Static_assert(sizeof(aid_pack_t) == 48, "pack");
_Static_assert(offsetof(aid_param_t, size) == 24, "size");
_Static_assert(offsetof(aid_req_t, status) == 80, "status");
_Static_assert(sizeof(aid_req_t) == 128, "req");
static aid_req_t *g_ring;
static volatile uint32_t *g_bell;
static uint32_t g_hwirq;
static void aid_open(void)
{
    int fl = open("/dev/aidma_list", O_RDWR), fm = open("/dev/dma_msi", O_RDWR);
    if (fl < 0 || fm < 0) { perror("open aidma_list / dma_msi"); exit(2); }
    g_ring = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fl, 0);
    if (g_ring == MAP_FAILED) { perror("mmap ring"); exit(2); }
    if (ioctl(fm, 0, &g_hwirq)) { perror("GET_MSI_HWIRQ"); exit(2); }
    g_bell = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fm, 0);
    if (g_bell == MAP_FAILED) { perror("mmap msi"); exit(2); }
    for (int i = 0; i < 32; i++) if (g_ring[i].status) { fprintf(stderr, "ring slot %d not free (%u)\n", i, g_ring[i].status); exit(2); }
}
static int8_t *aid_buf(size_t n)
{
    int fd = open("/dev/ai_dma", O_RDWR);
    if (fd < 0) { perror("open ai_dma"); exit(2); }
    int8_t *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) { perror("mmap ai_dma"); exit(2); }
    return p;
}
static void aid_kick(void)
{
    __sync_synchronize();
    *g_bell = g_hwirq;
    __sync_synchronize();
}
/* wait until slots [0, n) are DONE; returns ns, or 0 on timeout (the caller must not unmap: the DMA may still run) */
static uint64_t aid_wait(int n, uint64_t t0, uint64_t tmo_ns)
{
    for (;;) {
        int d = 0;
        for (int i = 0; i < n; i++) d += g_ring[i].status == 3;
        uint64_t t = now_ns();
        if (d == n) return t - t0;
        if (t - t0 > tmo_ns) return 0;
    }
}
static void aid_stuck(int n)
{
    fprintf(stderr, "AI DMA TIMEOUT:");
    for (int i = 0; i < n; i++) fprintf(stderr, " %u", g_ring[i].status);
    fprintf(stderr, "\n");
    printf("RES dma TIMEOUT\n");
    fflush(stdout);
    sleep(20);                    /* keep the buffers mapped while a late transfer could still land */
    exit(9);
}
static int8_t *tcm_map_all(size_t *bs);
/* hwc dma copy BYTES NREQ DST REPS: NREQ requests of BYTES each (one per controller, <= 8), src = one /dev/ai_dma
 * buffer, DST = buf (another /dev/ai_dma buffer) | tcmB (TCM block B; NREQ requests spread over blocks B..) */
static int dma_copy(size_t by, int nr, const char *dst, int reps)
{
    if (nr < 1 || nr > 8 || by < 512 || by % 512 || by * nr > (4u << 20)) { fprintf(stderr, "bad size\n"); return 1; }
    aid_open();
    int8_t *s = aid_buf(by * nr), *d;
    size_t bs = 0;
    if (!strncmp(dst, "tcm", 3)) {
        int8_t *t = tcm_map_all(&bs);
        int b = atoi(dst + 3);
        if (by > bs) { fprintf(stderr, "bytes > tcm block\n"); return 1; }
        d = t + (size_t)b * bs;                      /* request i -> block b + i (each starts a block) */
        if (b + nr > 8) { fprintf(stderr, "blocks\n"); return 1; }
    } else d = aid_buf(by * nr);
    const size_t dstep = bs ? bs : by;
    double *ts = malloc(sizeof(double) * reps);
    for (int r = 0; r < reps; r++) {
        for (size_t i = 0; i < by * nr; i++) s[i] = (int8_t)(i * 7 + r);
        for (int q = 0; q < nr; q++) memset(d + q * dstep, 0, by);
        for (int q = 0; q < nr; q++) {
            aid_req_t *R = &g_ring[q];
            memset((void *)&R->p, 0, sizeof R->p);
            R->p.src = s + q * by;
            R->p.dst = d + q * dstep;
            R->p.pid = getpid();
            R->p.size = by;
        }
        __sync_synchronize();
        for (int q = 0; q < nr; q++) g_ring[q].status = 1;
        const uint64_t t0 = now_ns();
        aid_kick();
        uint64_t dt = aid_wait(nr, t0, 2000000000ull);
        if (!dt) aid_stuck(nr);
        ts[r] = dt;
        size_t bad = 0;
        for (int q = 0; q < nr; q++)
            for (size_t i = 0; i < by; i++) bad += d[q * dstep + i] != s[q * by + i];
        for (int q = 0; q < nr; q++) g_ring[q].status = 0;
        if (bad) { printf("RES dma copy MISMATCH bytes=%zu of %zu rep=%d\n", bad, by * nr, r); return 3; }
    }
    qsort(ts, reps, sizeof(double), cmpd);
    printf("RES dma copy cpu=%d bytes=%zu nreq=%d dst=%s reps=%d us_med=%.1f us_min=%.1f us_max=%.1f GBps_med=%.3f verified=1\n",
           sched_getcpu(), by, nr, dst, reps, ts[reps / 2] / 1e3, ts[0] / 1e3, ts[reps - 1] / 1e3, by * nr / ts[reps / 2]);
    return 0;
}
/* hwc dma pack M K MR KR TR MODE: int8 pack-engine probe; src byte = m (MODE 0) or k (MODE 1); prints dst bytes */
static int dma_pack(int M, int K, int MR, int KR, int tr, int mode, int pk)
{
    aid_open();
    const size_t Mp = (M + MR - 1) / MR * MR, Kp = (K + KR - 1) / KR * KR, out = Mp * Kp;
    int8_t *s = aid_buf(((size_t)M * K + 4095) & ~4095ul), *d = aid_buf((out + 4095) & ~4095ul);
    for (int m = 0; m < M; m++) for (int k = 0; k < K; k++) s[m * K + k] = (int8_t)(mode ? k : m);
    memset(d, 0x7f, out);
    aid_req_t *R = &g_ring[0];
    memset((void *)&R->p, 0, sizeof R->p);
    R->p.src = s; R->p.dst = d; R->p.pid = getpid(); R->p.is_sgdg = 1; R->p.size = (size_t)M * K;
    R->p.ai.m_size = M; R->p.ai.k_size = K; R->p.ai.mr_size = MR; R->p.ai.kr_size = KR;
    R->p.ai.pack = pk; R->p.ai.transpose = tr; R->p.ai.pad_value = 0; R->p.ai.ele_size = 1;
    __sync_synchronize();
    R->status = 1;
    uint64_t t0 = now_ns();
    aid_kick();
    uint64_t dt = aid_wait(1, t0, 2000000000ull);
    if (!dt) aid_stuck(1);
    printf("RES dma pack M=%d K=%d MR=%d KR=%d tr=%d pack=%d mode=%s us=%.1f out_bytes=%zu\n", M, K, MR, KR, tr, pk, mode ? "k" : "m", dt / 1e3, out);
    for (size_t i = 0; i < out && i < 1024; i += 32) {
        printf("PK %5zu:", i);
        for (size_t j = i; j < i + 32 && j < out; j++) printf(" %d", d[j]);
        printf("\n");
    }
    R->status = 0;
    return 0;
}

static int8_t *tcm_map_all(size_t *bs)
{
    int fd = open("/dev/tcm", O_RDWR | O_SYNC);
    if (fd < 0) { perror("open /dev/tcm"); exit(2); }
    tcm_info_t in;
    if (ioctl(fd, TCM_INFO_GET, &in)) { perror("TCM_INFO_GET"); exit(2); }
    *bs = in.block_size;
    void *p = mmap(NULL, in.block_size * in.block_num, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) { perror("mmap tcm all"); exit(2); }
    return p;
}


/* dmab (k3_kernopt5): dma stream BYTES NREQ TCMBLK MS: back-to-back DDR -> TCM copies (NREQ <= 7 requests of BYTES into
 * block TCMBLK and the next ones of the pair) for MS ms, no per-rep verification (one at the end); GB/s */
static int dma_stream(size_t by, int nr, int blk, int ms)
{
    if (nr < 1 || nr > 7 || by < 512 || by % 512) { fprintf(stderr, "bad size\n"); return 1; }
    aid_open();
    size_t bs = 0;
    int8_t *t = tcm_map_all(&bs);
    if ((size_t)nr * by > bs) { fprintf(stderr, "nreq x bytes > one tcm block\n"); return 1; }
    int8_t *s = aid_buf(by * nr), *d = t + (size_t)blk * bs;
    for (size_t i = 0; i < by * nr; i++) s[i] = (int8_t)(i * 13 + 1);
    wait_epoch();
    uint64_t t0 = now_ns(), t1, n = 0;
    do {
        for (int q = 0; q < nr; q++) {
            aid_req_t *R = &g_ring[q];
            memset((void *)&R->p, 0, sizeof R->p);
            R->p.src = s + q * by; R->p.dst = d + q * by; R->p.pid = getpid(); R->p.size = by;
        }
        __sync_synchronize();
        for (int q = 0; q < nr; q++) g_ring[q].status = 1;
        const uint64_t ts = now_ns();
        aid_kick();
        if (!aid_wait(nr, ts, 2000000000ull)) aid_stuck(nr);
        for (int q = 0; q < nr; q++) g_ring[q].status = 0;
        n++;
        t1 = now_ns();
    } while (t1 - t0 < (uint64_t)ms * 1000000ull);
    size_t bad = 0;
    for (size_t i = 0; i < by * nr; i++) bad += d[i] != s[i];
    printf("RES dma stream cpu=%d bytes=%zu nreq=%d blk=%d rounds=%llu us_per_round=%.1f GBps=%.3f bad=%zu\n", sched_getcpu(), by, nr, blk,
           (unsigned long long)n, (t1 - t0) / 1e3 / n, (double)by * nr * n / (t1 - t0), bad);
    return bad ? 3 : 0;
}
/* dmab (k3_kernopt6): dma multi BYTES NREQ MS: rounds of NREQ (<= 7) concurrent DDR -> TCM copies, request q into TCM
 * block q (different pairs), sources NREQ disjoint parts of one /dev/ai_dma buffer; one end verification; GB/s */
static int dma_multi(size_t by, int nr, int ms)
{
    if (nr < 1 || nr > 7 || by < 512 || by % 512 || by * nr > (4u << 20)) { fprintf(stderr, "bad size\n"); return 1; }
    aid_open();
    size_t bs = 0;
    int8_t *t = tcm_map_all(&bs);
    if (by > bs) { fprintf(stderr, "bytes > tcm block\n"); return 1; }
    int8_t *s = aid_buf(by * nr);
    for (size_t i = 0; i < by * nr; i++) s[i] = (int8_t)(i * 13 + 1);
    wait_epoch();
    uint64_t t0 = now_ns(), t1, n = 0;
    do {
        for (int q = 0; q < nr; q++) {
            aid_req_t *R = &g_ring[q];
            memset((void *)&R->p, 0, sizeof R->p);
            R->p.src = s + q * by; R->p.dst = t + (size_t)q * bs; R->p.pid = getpid(); R->p.size = by;
        }
        __sync_synchronize();
        for (int q = 0; q < nr; q++) g_ring[q].status = 1;
        const uint64_t ts = now_ns();
        aid_kick();
        if (!aid_wait(nr, ts, 2000000000ull)) aid_stuck(nr);
        for (int q = 0; q < nr; q++) g_ring[q].status = 0;
        n++;
        t1 = now_ns();
    } while (t1 - t0 < (uint64_t)ms * 1000000ull);
    size_t bad = 0;
    for (int q = 0; q < nr; q++) for (size_t i = 0; i < by; i++) bad += t[(size_t)q * bs + i] != s[q * by + i];
    printf("RES dma multi cpu=%d bytes=%zu nreq=%d rounds=%llu us_per_round=%.1f GBps=%.3f bad=%zu\n", sched_getcpu(), by, nr,
           (unsigned long long)n, (t1 - t0) / 1e3 / n, (double)by * nr * n / (t1 - t0), bad);
    return bad ? 3 : 0;
}
/* dmab dma packv M K: pack engine M x K int8 (random) -> MR 16 x KR 16 panels, tr 0, into a /dev/ai_dma buffer; compared
 * with the k3ir A layout [m-block of 16][k-slab of 16][16 rows x 16 B] (zero padding); time */
static int dma_packv(int M, int K)
{
    aid_open();
    const int MR = 16, KR = 16;
    const size_t Mp = (M + MR - 1) / MR * MR, Kp = (K + KR - 1) / KR * KR, out = Mp * Kp;
    int8_t *s = aid_buf(((size_t)M * K + 4095) & ~4095ul), *d = aid_buf((out + 4095) & ~4095ul);
    for (size_t i = 0; i < (size_t)M * K; i++) s[i] = (int8_t)((i * 2654435761u) >> 13);
    double best = 1e30;
    for (int rep = 0; rep < 5; rep++) {
        memset(d, 0x55, out);
        aid_req_t *R = &g_ring[0];
        memset((void *)&R->p, 0, sizeof R->p);
        R->p.src = s; R->p.dst = d; R->p.pid = getpid(); R->p.is_sgdg = 1; R->p.size = (size_t)M * K;
        R->p.ai.m_size = M; R->p.ai.k_size = K; R->p.ai.mr_size = MR; R->p.ai.kr_size = KR;
        R->p.ai.pack = 1; R->p.ai.transpose = 0; R->p.ai.pad_value = 0; R->p.ai.ele_size = 1;
        __sync_synchronize();
        R->status = 1;
        uint64_t t0 = now_ns();
        aid_kick();
        uint64_t dt = aid_wait(1, t0, 2000000000ull);
        if (!dt) aid_stuck(1);
        R->status = 0;
        if (dt < best) best = dt;
    }
    size_t bad = 0, first = (size_t)-1;
    for (size_t mb = 0; mb < Mp / MR; mb++)
        for (size_t ks = 0; ks < Kp / KR; ks++)
            for (int r = 0; r < MR; r++)
                for (int k = 0; k < KR; k++) {
                    const size_t m = mb * MR + r, kk = ks * KR + k;
                    const int8_t ref = (m < (size_t)M && kk < (size_t)K) ? s[m * K + kk] : 0;
                    const size_t o = ((mb * (Kp / KR) + ks) * MR + r) * KR + k;
                    if (d[o] != ref) { if (first == (size_t)-1) first = o; bad++; }
                }
    printf("RES dma packv M=%d K=%d us_best=%.1f GBps=%.3f bad=%zu first_bad=%lld\n", M, K, best / 1e3, (double)M * K / best, bad,
           bad ? (long long)first : -1ll);
    return 0;
}

int main(int argc, char **argv)
{
    const char *e = getenv("CPU");
    if (!e) return real_main(argc, argv);
    g_cpu = atoi(e);
    targ a = {argc, argv, 0};
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, 16u << 20);
    pthread_t t;
    pthread_create(&t, &at, thr, &a);
    pthread_join(t, NULL);
    fflush(stdout);
    if (a.rc >= 10) fprintf(stderr, "placement on cpu %d failed (%d)\n", g_cpu, a.rc);
    return a.rc;
}

static int real_main(int argc, char **argv)
{
    g_vlenb = __riscv_vlenb();
    if (argc < 2) return 1;
    const char *cmd = argv[1];
    if (!strcmp(cmd, "now")) { printf("%llu\n", (unsigned long long)now_ns()); return 0; }
    const int cpu = sched_getcpu();
    if (!strcmp(cmd, "lat")) {
        size_t kb = atol(argv[2]);
        uint64_t ms = argc > 3 ? atol(argv[3]) : 300;
        uint64_t *b = big(kb * 1024);
        chase_build(b, kb * 1024);
        wait_epoch();
        printf("RES lat cpu=%d kb=%zu ns=%.2f\n", cpu, kb, chase_run(b, ms));
        return 0;
    }
    if (!strcmp(cmd, "bw")) {
        const char *m = argv[2];
        size_t n = (size_t)atol(argv[3]) << 20;
        double secs = atof(argv[4]);
        size_t st = argc > 5 ? atol(argv[5]) : 64;
        int8_t *a = big(n), *b = !strcmp(m, "copy") ? big(n) : NULL;
        wait_epoch();
        uint64_t t0 = now_ns(), t1, bytes = 0, lines = 0;
        do {
            if (!strcmp(m, "read")) { g_sink += rd(a, n); bytes += n; }
            else if (!strcmp(m, "read4")) { g_sink += rd4(a, n); bytes += n; }
            else if (!strcmp(m, "write")) { wr(a, n); bytes += n; }
            else if (!strcmp(m, "copy")) { cp(b, a, n); bytes += 2 * n; }
            else { g_sink += rstride(a, n, st); lines += n / st; bytes += (n / st) * 64; }
            t1 = now_ns();
        } while ((t1 - t0) < secs * 1e9);
        printf("RES bw cpu=%d mode=%s stride=%zu GBps=%.3f lines_per_ns=%.4f\n", cpu, m, st, bytes / (double)(t1 - t0),
               lines / (double)(t1 - t0));
        return 0;
    }
    if (!strcmp(cmd, "burst")) {
        size_t n = (size_t)atol(argv[2]) << 20;
        uint64_t on = atol(argv[3]) * 1000ull, off = atol(argv[4]) * 1000ull;
        double secs = atof(argv[5]);
        int8_t *a = big(n);
        const size_t chunk = 64 << 10;
        wait_epoch();
        uint64_t t0 = now_ns(), bytes = 0, ton = 0, pos = 0;
        while (now_ns() - t0 < secs * 1e9) {
            uint64_t b0 = now_ns();
            while (now_ns() - b0 < on) { g_sink += rd(a + pos, chunk); bytes += chunk; pos += chunk; if (pos + chunk > n) pos = 0; }
            ton += now_ns() - b0;
            uint64_t s0 = now_ns();
            while (now_ns() - s0 < off) {
            }
        }
        printf("RES burst cpu=%d on_us=%llu off_us=%llu GBps_on=%.3f GBps_avg=%.3f\n", cpu, (unsigned long long)(on / 1000),
               (unsigned long long)(off / 1000), bytes / (double)ton, bytes / (double)(now_ns() - t0));
        return 0;
    }
    if (!strcmp(cmd, "work")) {
        const char *k = argv[2];
        size_t n = (size_t)atol(argv[3]) << 10;
        double secs = atof(argv[4]);
        int8_t *a = big(n);
        uint64_t *cb = NULL;
        if (!strcmp(k, "chase")) { cb = (uint64_t *)a; chase_build(cb, n); }
        /* one unit ~ 100-300 us of work alone */
        const size_t slabs = 4096;
        double *ts = malloc(sizeof(double) * 200000);
        int nu = 0;
        wait_epoch();
        uint64_t t0 = now_ns();
        uint64_t *pp = cb ? (uint64_t *)cb[0] : NULL;
        size_t pos = 0;
        while (now_ns() - t0 < secs * 1e9 && nu < 200000) {
            uint64_t u0 = now_ns();
            if (!strcmp(k, "ime")) g_sink += ime_loop(a, n, slabs);
            else if (!strcmp(k, "l2read")) { for (int r = 0; r < 4; r++) { size_t c = 64 << 10; g_sink += rd(a + pos, c); pos += c; if (pos + c > n) pos = 0; } }
            else { for (int i = 0; i < 2048; i++) pp = (uint64_t *)*pp; }
            ts[nu++] = (now_ns() - u0) / 1000.0;
        }
        g_sink += (uint64_t)pp;
        double tot = 0;
        for (int i = 0; i < nu; i++) tot += ts[i];
        qsort(ts, nu, sizeof(double), cmpd);
        printf("RES work cpu=%d kind=%s kb=%zu units=%d unit_us_med=%.2f p10=%.2f p90=%.2f p99=%.2f mean=%.2f\n", cpu, k, n >> 10, nu,
               ts[nu / 2], ts[nu / 10], ts[nu * 9 / 10], ts[nu * 99 / 100], tot / nu);
        return 0;
    }
    if (!strcmp(cmd, "ime")) {      /* hwc ime KB: IME loop rate on a heap buffer */
        size_t n = (size_t)atol(argv[2]) << 10;
        int8_t *a = big(n);
        wait_epoch();
        double gb, r = ime_rate(a, n, 300, &gb);
        printf("RES ime cpu=%d src=heap kb=%zu MAC_per_ns=%.1f operand_GBps=%.2f\n", cpu, n >> 10, r, gb);
        return 0;
    }
    if (!strcmp(cmd, "dma")) {
        if (!strcmp(argv[2], "info")) { aid_open(); printf("RES dma_info hwirq=%u ring_free=32\n", g_hwirq); return 0; }
        if (!strcmp(argv[2], "copy")) return dma_copy(atol(argv[3]), atoi(argv[4]), argv[5], argc > 6 ? atoi(argv[6]) : 5);
        if (!strcmp(argv[2], "stream")) return dma_stream(atol(argv[3]), atoi(argv[4]), atoi(argv[5]), atoi(argv[6]));
        if (!strcmp(argv[2], "multi")) return dma_multi(atol(argv[3]), atoi(argv[4]), atoi(argv[5]));
        if (!strcmp(argv[2], "packv")) return dma_packv(atoi(argv[3]), atoi(argv[4]));
        if (!strcmp(argv[2], "pack")) return dma_pack(atoi(argv[3]), atoi(argv[4]), atoi(argv[5]), atoi(argv[6]), atoi(argv[7]), atoi(argv[8]), argc > 9 ? atoi(argv[9]) : 1);
    }
    if (!strcmp(cmd, "tcm")) {
        const char *s = argv[2];
        if (!strcmp(s, "info")) {
            int fd = open("/dev/tcm", O_RDONLY);
            if (fd < 0) { perror("open"); return 2; }
            tcm_info_t in;
            if (ioctl(fd, TCM_INFO_GET, &in)) { perror("TCM_INFO_GET"); return 2; }
            printf("RES tcm_info base=%p block_size=0x%zx block_num=%zu\n", in.base, in.block_size, in.block_num);
            for (uint32_t b = 0; b < in.block_num; b++) {
                tcm_block_info_t bi = {.block_id = b};
                if (ioctl(fd, TCM_BLOCK_INFO_GET, &bi)) { perror("TCM_BLOCK_INFO_GET"); return 2; }
                printf("RES tcm_block id=%u phys=0x%llx size=0x%llx cpu_mask=0x%llx\n", b, (unsigned long long)bi.phys,
                       (unsigned long long)bi.size, (unsigned long long)bi.cpu_affinity_mask);
            }
            return 0;
        }
        int blk = atoi(argv[3]);
        size_t bs, kb = argc > 4 ? atol(argv[4]) : 256;
        int8_t *t = tcm_map(blk, &bs);
        if (kb * 1024 > bs) kb = bs / 1024;
        if (!strcmp(s, "probe")) {
            uint64_t t0 = now_ns();
            volatile uint64_t *v = (volatile uint64_t *)t;
            uint64_t x = v[0];
            uint64_t t1 = now_ns();
            v[1] = x + 1;
            uint64_t t2 = now_ns();
            printf("RES tcm_probe cpu=%d blk=%d load_ns=%llu store_ns=%llu\n", cpu, blk, (unsigned long long)(t1 - t0),
                   (unsigned long long)(t2 - t1));
            return 0;
        }
        if (!strcmp(s, "lat")) {
            chase_build((uint64_t *)t, kb * 1024);
            printf("RES tcm_lat cpu=%d blk=%d kb=%zu ns=%.2f\n", cpu, blk, kb, chase_run((uint64_t *)t, 200));
            return 0;
        }
        if (!strcmp(s, "bw") || !strcmp(s, "wbw")) {
            size_t n = kb * 1024;
            const int w = !strcmp(s, "wbw");
            uint64_t t0 = now_ns(), t1, by = 0;
            do { if (w) wr(t, n); else g_sink += rd(t, n); by += n; t1 = now_ns(); } while (t1 - t0 < 200000000ull);
            printf("RES tcm_%s cpu=%d blk=%d kb=%zu GBps=%.3f\n", w ? "wbw" : "rbw", cpu, blk, kb, by / (double)(t1 - t0));
            return 0;
        }
        if (!strcmp(s, "ime")) {
            wait_epoch();
            double gb, r = ime_rate(t, kb * 1024, 300, &gb);
            printf("RES ime cpu=%d src=tcm blk=%d kb=%zu MAC_per_ns=%.1f operand_GBps=%.2f\n", cpu, blk, kb, r, gb);
            return 0;
        }
        if (!strcmp(s, "amo")) {
            uint64_t *p = (uint64_t *)t;
            uint64_t old = __atomic_fetch_add(p, 1, __ATOMIC_SEQ_CST);
            printf("RES tcm_amo cpu=%d blk=%d ok old=%llu\n", cpu, blk, (unsigned long long)old);
            return 0;
        }
        if (!strcmp(s, "lr")) {
            uint64_t *p = (uint64_t *)t;
            uint64_t exp = *p;
            int ok = __atomic_compare_exchange_n(p, &exp, exp + 1, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
            printf("RES tcm_lrsc cpu=%d blk=%d ok=%d\n", cpu, blk, ok);
            return 0;
        }
    }
    fprintf(stderr, "bad args\n");
    return 1;
}
