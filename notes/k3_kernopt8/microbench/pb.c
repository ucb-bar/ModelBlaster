#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <time.h>
#include <sched.h>
#include <riscv_vector.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
static uint8_t buf[8192] __attribute__((aligned(64)));
static uint32_t idx[8] = {0,4,1,5,2,6,3,7};
#define N 200000
#define R(name, ...) do { double t0=now(); for (long i=0;i<N;i++){ __VA_ARGS__; __asm__ volatile("":::"memory"); } double c=(now()-t0)/N*1e9*2.2; printf("%-44s %7.1f cyc/iter\n", name, c);} while(0)
int main(){ cpu_set_t s; CPU_ZERO(&s); CPU_SET(0,&s); sched_setaffinity(0,sizeof s,&s);
 vuint32m1_t vi = __riscv_vle32_v_u32m1(idx, 8);
 vuint8m1_t x = __riscv_vle8_v_u8m1(buf, 32);
 vfloat32m4_t f = __riscv_vle32_v_f32m4((float*)buf, 32);
 R("vse8 m1 vl32 (x2)", __riscv_vse8_v_u8m1(buf+64, x, 32); __riscv_vse8_v_u8m1(buf+128, x, 32));
 R("vrgather e32 m1 vl8 + vse8 (x2)", { vuint32m1_t y=__riscv_vrgather_vv_u32m1(__riscv_vreinterpret_v_u8m1_u32m1(x), vi, 8); __riscv_vse32_v_u32m1((uint32_t*)(buf+64), y, 8);
     vuint32m1_t z=__riscv_vrgather_vv_u32m1(__riscv_vreinterpret_v_u8m1_u32m1(x), vi, 8); __riscv_vse32_v_u32m1((uint32_t*)(buf+128), z, 8);});
 R("2 x vsse32 vl4 stride 8 (x2)", { vuint32m1_t w=__riscv_vreinterpret_v_u8m1_u32m1(x); __riscv_vsse32_v_u32m1((uint32_t*)(buf+64), 8, w, 4); __riscv_vsse32_v_u32m1((uint32_t*)(buf+68), 8, __riscv_vslidedown_vx_u32m1(w,4,8), 4);
     __riscv_vsse32_v_u32m1((uint32_t*)(buf+128), 8, w, 4); __riscv_vsse32_v_u32m1((uint32_t*)(buf+132), 8, __riscv_vslidedown_vx_u32m1(w,4,8), 4);});
 R("vssseg2e32? no: vsseg2e32 vl4 (x2)", { vuint32m1_t w=__riscv_vreinterpret_v_u8m1_u32m1(x); vuint32m1x2_t t2=__riscv_vcreate_v_u32m1x2(w, __riscv_vslidedown_vx_u32m1(w,4,8)); __riscv_vsseg2e32_v_u32m1x2((uint32_t*)(buf+64), t2, 4);
     __riscv_vsseg2e32_v_u32m1x2((uint32_t*)(buf+128), t2, 4);});
 R("vfadd e32 m4 vl32 x4", { f=__riscv_vfadd_vv_f32m4(f,f,32); f=__riscv_vfadd_vv_f32m4(f,f,32); f=__riscv_vfadd_vv_f32m4(f,f,32); f=__riscv_vfadd_vv_f32m4(f,f,32);});
 R("vfadd e32 m4 indep x4", { vfloat32m4_t a=__riscv_vfadd_vv_f32m4(f,f,32); vfloat32m4_t b=__riscv_vfmul_vv_f32m4(f,f,32); vfloat32m4_t c=__riscv_vfsub_vv_f32m4(f,f,32); vfloat32m4_t d=__riscv_vfmax_vv_f32m4(f,f,32); __riscv_vse32_v_f32m4((float*)(buf+256),a,32);__riscv_vse32_v_f32m4((float*)(buf+512),b,32);__riscv_vse32_v_f32m4((float*)(buf+1024),c,32);__riscv_vse32_v_f32m4((float*)(buf+2048),d,32);});
 R("vse32 m4 x4", { __riscv_vse32_v_f32m4((float*)(buf+256),f,32);__riscv_vse32_v_f32m4((float*)(buf+512),f,32);__riscv_vse32_v_f32m4((float*)(buf+1024),f,32);__riscv_vse32_v_f32m4((float*)(buf+2048),f,32);});
 R("vfncvt xu u16m2 + 2 vnsrl u8m1", { vuint16m2_t h=__riscv_vfncvt_xu_f_w_u16m2(f,32); __riscv_vse8_v_u8m1(buf+64, __riscv_vnsrl_wx_u8m1(h,8,32),32); __riscv_vse8_v_u8m1(buf+128, __riscv_vnsrl_wx_u8m1(h,0,32),32);});
 R("vlseg8e32 m1 vl8 + vssseg8e32 (xpp)", { vuint32m1x8_t q=__riscv_vlseg8e32_v_u32m1x8((const uint32_t*)buf, 8); __riscv_vssseg8e32_v_u32m1x8((uint32_t*)(buf+4096), 64, q, 8);});
 R("vfcvt x.f m4", { vint32m4_t q=__riscv_vfcvt_x_f_v_i32m4(f,32); __riscv_vse32_v_i32m4((int32_t*)(buf+256),q,32);});
 return 0; }
