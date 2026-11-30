#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <time.h>
#include <sched.h>
#include <riscv_vector.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
static uint8_t buf[65536] __attribute__((aligned(64)));
static uint32_t idx[8] = {0,4,1,5,2,6,3,7};
#define N 100000
#define R(name, ...) do { double t0=now(); for (long i=0;i<N;i++){ const long o = (i & 63) * 512; __VA_ARGS__; __asm__ volatile("":::"memory"); } double c=(now()-t0)/N*1e9*2.2; printf("%-48s %7.1f cyc/iter\n", name, c);} while(0)
int main(){ cpu_set_t s; CPU_ZERO(&s); CPU_SET(0,&s); sched_setaffinity(0,sizeof s,&s);
 vuint32m1_t vi = __riscv_vle32_v_u32m1(idx, 8);
 R("vle8 m1 + vse8 m1", vuint8m1_t x=__riscv_vle8_v_u8m1(buf+o, 32); __riscv_vse8_v_u8m1(buf+o+64, x, 32));
 R("vle8 m1 + vrgather e32 vl8 + vse8", vuint8m1_t x=__riscv_vle8_v_u8m1(buf+o, 32); vuint32m1_t y=__riscv_vrgather_vv_u32m1(__riscv_vreinterpret_v_u8m1_u32m1(x), vi, 8); __riscv_vse32_v_u32m1((uint32_t*)(buf+o+64), y, 8));
 R("vle32 m4 + vse32 m4", vfloat32m4_t f=__riscv_vle32_v_f32m4((float*)(buf+o), 32); __riscv_vse32_v_f32m4((float*)(buf+o+256), f, 32));
 R("vle32 m4", vfloat32m4_t f=__riscv_vle32_v_f32m4((float*)(buf+o), 32); __asm__ volatile("" :: "vr"(f)));
 R("vle32 m4 + vfadd", vfloat32m4_t f=__riscv_vle32_v_f32m4((float*)(buf+o), 32); f=__riscv_vfadd_vv_f32m4(f,f,32); __asm__ volatile("" :: "vr"(f)));
 R("vle32 m4 + fncvt u16 + 2 vnsrl + 2 vse8", vfloat32m4_t f=__riscv_vle32_v_f32m4((float*)(buf+o), 32); vuint16m2_t h=__riscv_vfncvt_xu_f_w_u16m2(f,32); __riscv_vse8_v_u8m1(buf+o+256, __riscv_vnsrl_wx_u8m1(h,8,32),32); __riscv_vse8_v_u8m1(buf+o+320, __riscv_vnsrl_wx_u8m1(h,0,32),32));
 R("  ... + 2 vrgather", vfloat32m4_t f=__riscv_vle32_v_f32m4((float*)(buf+o), 32); vuint16m2_t h=__riscv_vfncvt_xu_f_w_u16m2(f,32); 
   __riscv_vse32_v_u32m1((uint32_t*)(buf+o+256), __riscv_vrgather_vv_u32m1(__riscv_vreinterpret_v_u8m1_u32m1(__riscv_vnsrl_wx_u8m1(h,8,32)), vi, 8),8);
   __riscv_vse32_v_u32m1((uint32_t*)(buf+o+320), __riscv_vrgather_vv_u32m1(__riscv_vreinterpret_v_u8m1_u32m1(__riscv_vnsrl_wx_u8m1(h,0,32)), vi, 8),8));
 R("vlseg8e32 m1 vl8 + vssseg8e32 (xpp)", vuint32m1x8_t q=__riscv_vlseg8e32_v_u32m1x8((const uint32_t*)(buf+o), 8); __riscv_vssseg8e32_v_u32m1x8((uint32_t*)(buf+32768+o), 64, q, 8));
 return 0; }
