/* c5bench.c (idle-opt K1, session 4): fp16 1x1 microkernel ceiling, L1-resident operands (X block KB x 32 packed,
 * W panel), one tile repeated. Timing only (no correctness), to split the in-model gap into microkernel vs memory.
 *   rows6 : 6 accumulators e32m4, weights from 6 row pointers (the deployed form; noinline)
 *   pk6   : 6 accumulators, weights packed [k][6] (one pointer, flh offsets 0..10)
 *   pk6u2 : pk6 unrolled x2
 *   pk7   : 7 accumulators, packed [k][7]
 *   freg6 : 6 accumulators, weights fixed in FP registers (no scalar loads): the vector-only ceiling
 *   m8x3  : 3 accumulators e32m8 (64 pixels), packed [k][3]
 *   c5bench CPU REPS */
#define _GNU_SOURCE
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <riscv_vector.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
#define NI __attribute__((noinline))
#define WM(a,s,x) a=__riscv_vfwmacc_vf_f32m4(a,s,x,32)
NI void rows6(const _Float16 *X, const _Float16 *W, size_t IC, int KB, float *o) {
  vfloat32m4_t a0=__riscv_vfmv_v_f_f32m4(0,32),a1=a0,a2=a0,a3=a0,a4=a0,a5=a0;
  const _Float16 *q0=W,*q1=W+IC,*q2=W+2*IC,*q3=W+3*IC,*q4=W+4*IC,*q5=W+5*IC;
  for (int k=0;k<KB;k++){ vfloat16m2_t x=__riscv_vle16_v_f16m2(X+(size_t)k*32,32); WM(a0,q0[k],x);WM(a1,q1[k],x);WM(a2,q2[k],x);WM(a3,q3[k],x);WM(a4,q4[k],x);WM(a5,q5[k],x);}
  vfloat32m4_t s=__riscv_vfadd_vv_f32m4(__riscv_vfadd_vv_f32m4(__riscv_vfadd_vv_f32m4(a0,a1,32),__riscv_vfadd_vv_f32m4(a2,a3,32),32),__riscv_vfadd_vv_f32m4(a4,a5,32),32); __riscv_vse32_v_f32m4(o,s,32); }
NI void pk6(const _Float16 *X, const _Float16 *W, size_t IC, int KB, float *o) { (void)IC;
  vfloat32m4_t a0=__riscv_vfmv_v_f_f32m4(0,32),a1=a0,a2=a0,a3=a0,a4=a0,a5=a0;
  const _Float16 *q=W, *xp=X;
  for (int k=0;k<KB;k++){ vfloat16m2_t x=__riscv_vle16_v_f16m2(xp,32); WM(a0,q[0],x);WM(a1,q[1],x);WM(a2,q[2],x);WM(a3,q[3],x);WM(a4,q[4],x);WM(a5,q[5],x); q+=6; xp+=32; }
  vfloat32m4_t s=__riscv_vfadd_vv_f32m4(__riscv_vfadd_vv_f32m4(__riscv_vfadd_vv_f32m4(a0,a1,32),__riscv_vfadd_vv_f32m4(a2,a3,32),32),__riscv_vfadd_vv_f32m4(a4,a5,32),32); __riscv_vse32_v_f32m4(o,s,32); }
NI void pk6u2(const _Float16 *X, const _Float16 *W, size_t IC, int KB, float *o) { (void)IC;
  vfloat32m4_t a0=__riscv_vfmv_v_f_f32m4(0,32),a1=a0,a2=a0,a3=a0,a4=a0,a5=a0;
  const _Float16 *q=W, *xp=X;
  for (int k=0;k<KB;k+=2){ vfloat16m2_t x=__riscv_vle16_v_f16m2(xp,32), y=__riscv_vle16_v_f16m2(xp+32,32); WM(a0,q[0],x);WM(a1,q[1],x);WM(a2,q[2],x);WM(a3,q[3],x);WM(a4,q[4],x);WM(a5,q[5],x);
    WM(a0,q[6],y);WM(a1,q[7],y);WM(a2,q[8],y);WM(a3,q[9],y);WM(a4,q[10],y);WM(a5,q[11],y); q+=12; xp+=64; }
  vfloat32m4_t s=__riscv_vfadd_vv_f32m4(__riscv_vfadd_vv_f32m4(__riscv_vfadd_vv_f32m4(a0,a1,32),__riscv_vfadd_vv_f32m4(a2,a3,32),32),__riscv_vfadd_vv_f32m4(a4,a5,32),32); __riscv_vse32_v_f32m4(o,s,32); }
NI void pk7(const _Float16 *X, const _Float16 *W, size_t IC, int KB, float *o) { (void)IC;
  vfloat32m4_t a0=__riscv_vfmv_v_f_f32m4(0,32),a1=a0,a2=a0,a3=a0,a4=a0,a5=a0,a6=a0;
  const _Float16 *q=W, *xp=X;
  for (int k=0;k<KB;k++){ vfloat16m2_t x=__riscv_vle16_v_f16m2(xp,32); WM(a0,q[0],x);WM(a1,q[1],x);WM(a2,q[2],x);WM(a3,q[3],x);WM(a4,q[4],x);WM(a5,q[5],x);WM(a6,q[6],x); q+=7; xp+=32; }
  vfloat32m4_t s=__riscv_vfadd_vv_f32m4(__riscv_vfadd_vv_f32m4(__riscv_vfadd_vv_f32m4(a0,a1,32),__riscv_vfadd_vv_f32m4(a2,a3,32),32),__riscv_vfadd_vv_f32m4(__riscv_vfadd_vv_f32m4(a4,a5,32),a6,32),32); __riscv_vse32_v_f32m4(o,s,32); }
NI void freg6(const _Float16 *X, const _Float16 *W, size_t IC, int KB, float *o) { (void)IC;
  vfloat32m4_t a0=__riscv_vfmv_v_f_f32m4(0,32),a1=a0,a2=a0,a3=a0,a4=a0,a5=a0;
  const _Float16 w0=W[0],w1=W[1],w2=W[2],w3=W[3],w4=W[4],w5=W[5]; const _Float16 *xp=X;
  for (int k=0;k<KB;k++){ vfloat16m2_t x=__riscv_vle16_v_f16m2(xp,32); WM(a0,w0,x);WM(a1,w1,x);WM(a2,w2,x);WM(a3,w3,x);WM(a4,w4,x);WM(a5,w5,x); xp+=32; }
  vfloat32m4_t s=__riscv_vfadd_vv_f32m4(__riscv_vfadd_vv_f32m4(__riscv_vfadd_vv_f32m4(a0,a1,32),__riscv_vfadd_vv_f32m4(a2,a3,32),32),__riscv_vfadd_vv_f32m4(a4,a5,32),32); __riscv_vse32_v_f32m4(o,s,32); }
#define WM8(a,s,x) a=__riscv_vfwmacc_vf_f32m8(a,s,x,64)
NI void m8x3(const _Float16 *X, const _Float16 *W, size_t IC, int KB, float *o) { (void)IC;
  vfloat32m8_t a0=__riscv_vfmv_v_f_f32m8(0,64),a1=a0,a2=a0; const _Float16 *q=W, *xp=X;
  for (int k=0;k<KB;k++){ vfloat16m4_t x=__riscv_vle16_v_f16m4(xp,64); WM8(a0,q[0],x);WM8(a1,q[1],x);WM8(a2,q[2],x); q+=3; xp+=64; }
  vfloat32m8_t s=__riscv_vfadd_vv_f32m8(__riscv_vfadd_vv_f32m8(a0,a1,64),a2,64); __riscv_vse32_v_f32m8(o,s,64); }
NI void p3x2(const _Float16 *X, const _Float16 *W, size_t IC, int KB, float *o) { (void)IC;
  vfloat32m4_t a0=__riscv_vfmv_v_f_f32m4(0,32),a1=a0,a2=a0,b0=a0,b1=a0,b2=a0;
  const _Float16 *q=W, *xp=X;
  for (int k=0;k<KB;k++){ vfloat16m2_t x=__riscv_vle16_v_f16m2(xp,32), y=__riscv_vle16_v_f16m2(xp+32,32); _Float16 w0=q[0],w1=q[1],w2=q[2];
    WM(a0,w0,x);WM(a1,w1,x);WM(a2,w2,x);WM(b0,w0,y);WM(b1,w1,y);WM(b2,w2,y); q+=3; xp+=64; }
  vfloat32m4_t s=__riscv_vfadd_vv_f32m4(__riscv_vfadd_vv_f32m4(__riscv_vfadd_vv_f32m4(a0,a1,32),__riscv_vfadd_vv_f32m4(a2,b0,32),32),__riscv_vfadd_vv_f32m4(b1,b2,32),32); __riscv_vse32_v_f32m4(o,s,32); }
NI void p2x3(const _Float16 *X, const _Float16 *W, size_t IC, int KB, float *o) { (void)IC;
  vfloat32m4_t a0=__riscv_vfmv_v_f_f32m4(0,32),a1=a0,b0=a0,b1=a0,c0=a0,c1=a0;
  const _Float16 *q=W, *xp=X;
  for (int k=0;k<KB;k++){ vfloat16m2_t x=__riscv_vle16_v_f16m2(xp,32), y=__riscv_vle16_v_f16m2(xp+32,32), z=__riscv_vle16_v_f16m2(xp+64,32); _Float16 w0=q[0],w1=q[1];
    WM(a0,w0,x);WM(a1,w1,x);WM(b0,w0,y);WM(b1,w1,y);WM(c0,w0,z);WM(c1,w1,z); q+=2; xp+=96; }
  vfloat32m4_t s=__riscv_vfadd_vv_f32m4(__riscv_vfadd_vv_f32m4(__riscv_vfadd_vv_f32m4(a0,a1,32),__riscv_vfadd_vv_f32m4(b0,b1,32),32),__riscv_vfadd_vv_f32m4(c0,c1,32),32); __riscv_vse32_v_f32m4(o,s,32); }
#define WM1(a,s,x) a=__riscv_vfwmacc_vf_f32m1(a,s,x,8)
NI void m1t6(const _Float16 *X, const _Float16 *W, size_t IC, int KB, float *o) { (void)IC;
  vfloat32m1_t a0=__riscv_vfmv_v_f_f32m1(0,8),a1=a0,a2=a0,a3=a0,a4=a0,a5=a0; const _Float16 *q=W, *xp=X;
  for (int k=0;k<KB;k++){ vfloat16mf2_t x=__riscv_vle16_v_f16mf2(xp,8); WM1(a0,q[0],x);WM1(a1,q[1],x);WM1(a2,q[2],x);WM1(a3,q[3],x);WM1(a4,q[4],x);WM1(a5,q[5],x); q+=6; xp+=32; }
  vfloat32m1_t s=__riscv_vfadd_vv_f32m1(__riscv_vfadd_vv_f32m1(__riscv_vfadd_vv_f32m1(a0,a1,8),__riscv_vfadd_vv_f32m1(a2,a3,8),8),__riscv_vfadd_vv_f32m1(a4,a5,8),8); __riscv_vse32_v_f32m1(o,s,8); }
#define WM2(a,s,x) a=__riscv_vfwmacc_vf_f32m2(a,s,x,16)
NI void m2t6(const _Float16 *X, const _Float16 *W, size_t IC, int KB, float *o) { (void)IC;
  vfloat32m2_t a0=__riscv_vfmv_v_f_f32m2(0,16),a1=a0,a2=a0,a3=a0,a4=a0,a5=a0; const _Float16 *q=W, *xp=X;
  for (int k=0;k<KB;k++){ vfloat16m1_t x=__riscv_vle16_v_f16m1(xp,16); WM2(a0,q[0],x);WM2(a1,q[1],x);WM2(a2,q[2],x);WM2(a3,q[3],x);WM2(a4,q[4],x);WM2(a5,q[5],x); q+=6; xp+=32; }
  vfloat32m2_t s=__riscv_vfadd_vv_f32m2(__riscv_vfadd_vv_f32m2(__riscv_vfadd_vv_f32m2(a0,a1,16),__riscv_vfadd_vv_f32m2(a2,a3,16),16),__riscv_vfadd_vv_f32m2(a4,a5,16),16); __riscv_vse32_v_f32m2(o,s,16); }
NI void m4vl4(const _Float16 *X, const _Float16 *W, size_t IC, int KB, float *o) { (void)IC;
  vfloat32m4_t a0=__riscv_vfmv_v_f_f32m4(0,4),a1=a0,a2=a0,a3=a0,a4=a0,a5=a0; const _Float16 *q=W, *xp=X;
  for (int k=0;k<KB;k++){ vfloat16m2_t x=__riscv_vle16_v_f16m2(xp,4); a0=__riscv_vfwmacc_vf_f32m4(a0,q[0],x,4);a1=__riscv_vfwmacc_vf_f32m4(a1,q[1],x,4);a2=__riscv_vfwmacc_vf_f32m4(a2,q[2],x,4);
    a3=__riscv_vfwmacc_vf_f32m4(a3,q[3],x,4);a4=__riscv_vfwmacc_vf_f32m4(a4,q[4],x,4);a5=__riscv_vfwmacc_vf_f32m4(a5,q[5],x,4); q+=6; xp+=32; }
  vfloat32m4_t s=__riscv_vfadd_vv_f32m4(__riscv_vfadd_vv_f32m4(__riscv_vfadd_vv_f32m4(a0,a1,4),__riscv_vfadd_vv_f32m4(a2,a3,4),4),__riscv_vfadd_vv_f32m4(a4,a5,4),4); __riscv_vse32_v_f32m4(o,s,4); }
typedef void (*fn)(const _Float16*,const _Float16*,size_t,int,float*);
int main(int argc, char **argv)
{
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(atoi(argv[1]), &cs); sched_setaffinity(0, sizeof cs, &cs);
    const int reps = atoi(argv[2]); const int KB = 256; const size_t IC = 256;
    _Float16 *X = aligned_alloc(64, 96 * KB * 2), *W = aligned_alloc(64, 8 * IC * 2); float *o = aligned_alloc(64, 4096);
    for (int i = 0; i < 96 * KB; i++) X[i] = (_Float16)((i % 17) * 0.01f);
    for (size_t i = 0; i < 8 * IC; i++) W[i] = (_Float16)((i % 13) * 0.001f);
    struct { const char *n; fn f; int macs_per_k; } V[] = {{"rows6", rows6, 6 * 32}, {"pk6", pk6, 6 * 32}, {"pk6u2", pk6u2, 6 * 32}, {"pk7", pk7, 7 * 32}, {"freg6", freg6, 6 * 32}, {"m8x3", m8x3, 3 * 64}, {"p3x2", p3x2, 6 * 32}, {"p2x3", p2x3, 6 * 32}, {"m1t6", m1t6, 6 * 8}, {"m2t6", m2t6, 6 * 16}, {"m4vl4", m4vl4, 6 * 4}};
    for (int v = 0; v < (int)(sizeof V / sizeof V[0]); v++) {
        double best = 1e9;
        for (int t = 0; t < 5; t++) { double s = now(); for (int r = 0; r < reps; r++) V[v].f(X, W, IC, KB, o); s = now() - s; if (s < best) best = s; }
        const double mac = (double)reps * KB * V[v].macs_per_k;
        printf("%-6s %.3f ms  %.2f GMAC/s  %.2f ns/k\n", V[v].n, best * 1e3, mac / best * 1e-9, best / ((double)reps * KB) * 1e9);
    }
    return 0;
}
