/* p2b CPU MHZ: A100 cost of the softmax pass-2 loop body pieces (asm, L1 data), cycles per iteration (256 elements) */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sched.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/syscall.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
static float buf[1024] __attribute__((aligned(64)));
#define REP 200000
#define LD "vle32.v v4,(%0)\n vle32.v v24,(%1)\n"
#define AR "vfsub.vv v4,v4,v16\n vfsub.vv v24,v24,v16\n vfmul.vf v8,v4,fa5\n vfadd.vv v12,v12,v4\n vfmul.vf v4,v24,fa5\n vfadd.vv v20,v20,v24\n"
#define CV "vsetvli zero,zero,e16,m2,ta,ma\n vfncvt.xu.f.w v8,v8\n vfncvt.xu.f.w v4,v4\n vsetvli zero,zero,e8,m1,ta,ma\n vnsrl.wi v6,v8,8\n vnsrl.wi v6,v4,8\n vnsrl.wi v8,v8,0\n vnsrl.wi v4,v4,0\n vsetvli zero,zero,e32,m4,ta,ma\n"
#define CVI "vsetvli zero,zero,e16,m2,ta,ma\n vfncvt.xu.f.w v8,v28\n vfncvt.xu.f.w v4,v28\n vsetvli zero,zero,e8,m1,ta,ma\n vnsrl.wi v6,v0,8\n vnsrl.wi v6,v2,8\n vnsrl.wi v7,v0,0\n vnsrl.wi v7,v2,0\n vsetvli zero,zero,e32,m4,ta,ma\n"
#define CVNS "vfncvt.xu.f.w v8,v8\n vfncvt.xu.f.w v4,v4\n vnsrl.wi v6,v8,8\n vnsrl.wi v6,v4,8\n vnsrl.wi v8,v8,0\n vnsrl.wi v4,v4,0\n"
#define VS3 "vsetvli zero,zero,e16,m2,ta,ma\n vsetvli zero,zero,e8,m1,ta,ma\n vsetvli zero,zero,e32,m4,ta,ma\n"
#define FRM "fsrmi zero,0\n fsrm a6\n"
#define EXP2 "vfmax.vf v4,v4,fa0\n vfmax.vf v24,v24,fa0\n vfcvt.x.f.v v8,v4\n vfcvt.x.f.v v28,v24\n vsll.vi v0,v8,23\n vfcvt.f.x.v v8,v8\n vfcvt.f.x.v v28,v28\n vfsub.vv v4,v4,v8\n vfsub.vv v24,v24,v28\n vsll.vi v28,v28,23\n vfmul.vf v8,v4,fa1\n vfmul.vf v12,v24,fa1\n vfadd.vf v8,v8,fa2\n vfadd.vf v12,v12,fa2\n vfmul.vv v8,v8,v4\n vfmul.vv v12,v12,v24\n vfadd.vf v8,v8,fa3\n vfadd.vf v12,v12,fa3\n vfmul.vv v8,v8,v4\n vfmul.vv v12,v12,v24\n vfadd.vf v8,v8,fa4\n vfadd.vf v12,v12,fa4\n vfmul.vv v8,v8,v4\n vfmul.vv v12,v12,v24\n vfadd.vf v8,v8,fa5\n vfadd.vf v12,v12,fa5\n vadd.vv v4,v0,v8\n vadd.vv v24,v28,v12\n"
#define EXP1 "vfmax.vf v4,v4,fa0\n vfcvt.x.f.v v8,v4\n vsll.vi v0,v8,23\n vfcvt.f.x.v v8,v8\n vfsub.vv v4,v4,v8\n vfmul.vf v8,v4,fa1\n vfadd.vf v8,v8,fa2\n vfmul.vv v8,v8,v4\n vfadd.vf v8,v8,fa3\n vfmul.vv v8,v8,v4\n vfadd.vf v8,v8,fa4\n vfmul.vv v8,v8,v4\n vfadd.vf v8,v8,fa5\n vadd.vv v4,v0,v8\n"
#define EXPI "vfmax.vf v4,v16,fa0\n vfmax.vf v24,v16,fa0\n vfcvt.x.f.v v8,v16\n vfcvt.x.f.v v28,v16\n vsll.vi v0,v20,23\n vfcvt.f.x.v v8,v20\n vfcvt.f.x.v v28,v20\n vfsub.vv v4,v16,v20\n vfsub.vv v24,v16,v20\n vsll.vi v28,v20,23\n vfmul.vf v8,v16,fa1\n vfmul.vf v12,v16,fa1\n vfadd.vf v8,v16,fa2\n vfadd.vf v12,v16,fa2\n vfmul.vv v8,v16,v20\n vfmul.vv v12,v16,v20\n vfadd.vf v8,v16,fa3\n vfadd.vf v12,v16,fa3\n vfmul.vv v8,v16,v20\n vfmul.vv v12,v16,v20\n vfadd.vf v8,v16,fa4\n vfadd.vf v12,v16,fa4\n vfmul.vv v8,v16,v20\n vfmul.vv v12,v16,v20\n vfadd.vf v8,v16,fa5\n vfadd.vf v12,v16,fa5\n vadd.vv v4,v16,v20\n vadd.vv v24,v16,v20\n"
#define B(name, body) { __asm__ volatile("vsetvli t0,zero,e32,m4,ta,ma\n vle32.v v16,(%0)\n vle32.v v12,(%0)\n vle32.v v20,(%0)\n vle32.v v28,(%0)\n frrm a6\n fmv.w.x fa0,zero\n fmv.w.x fa1,zero\n fmv.w.x fa2,zero\n fmv.w.x fa3,zero\n fmv.w.x fa4,zero\n fmv.w.x fa5,zero" ::"r"(buf):"t0","a6","memory","fa0","fa1","fa2","fa3","fa4","fa5"); \
  double t0=now(); for(long r=0;r<REP;r++) __asm__ volatile(body ::"r"(buf),"r"(buf+128):"v0","v1","v2","v3","v4","v6","v7","v28","v8","v12","v20","v24","memory"); \
  double c=(now()-t0)/REP*1e9*mhz/1000; printf("%-34s %7.1f cyc/iter %6.3f cyc/elem\n", name, c, c/256); }
int main(int argc,char**argv){ int cpu=atoi(argv[1]); double mhz=atof(argv[2]);
 if(cpu>=8){char b[32];int fd=open("/proc/set_ai_thread",O_WRONLY);int l=snprintf(b,32,"%ld\n",(long)syscall(SYS_gettid));if(fd<0||write(fd,b,l)!=l){perror("ai");exit(2);}close(fd);}
 cpu_set_t cs;CPU_ZERO(&cs);CPU_SET(cpu,&cs);if(sched_setaffinity(0,sizeof cs,&cs)){perror("aff");exit(3);} sched_yield();
 for(int i=0;i<1024;i++)buf[i]=1.0f+i*1e-3f;
 B("loads", LD) B("arith (6 m4)", AR) B("loads+arith", LD AR) B("cvt+nsrl dependent (+3 vsetvli)", CV) B("cvt+nsrl independent (+3 vsetvli)", CVI)
 B("3 vsetvli alone", VS3) B("bare body (ld ar cv)", LD AR CV) B("bare body + 4 frm pairs", LD AR FRM FRM CV FRM FRM)
 B("frm pair alone", FRM) B("frm pair + 1 m4 vfmul", FRM "vfmul.vf v8,v12,fa5\n") B("2 vfmul m4", "vfmul.vf v8,v12,fa5\n vfmul.vf v4,v12,fa5\n")
 B("exp2 x2 interleaved (as compiled)", EXP2) B("exp2 x1 chain", EXP1) B("exp2 x2 op mix independent", EXPI)
 B("vfcvt->vsll dep", "vfcvt.x.f.v v8,v4\n vsll.vi v0,v8,23\n") B("vfcvt->vfcvt dep", "vfcvt.x.f.v v8,v4\n vfcvt.f.x.v v4,v8\n") B("vfmul->vfadd dep", "vfmul.vf v8,v4,fa1\n vfadd.vf v4,v8,fa2\n") B("vsll->vadd dep", "vsll.vi v0,v8,23\n vadd.vv v8,v0,v4\n") B("vfadd->vadd (fp->int) dep", "vfadd.vf v8,v4,fa2\n vadd.vv v4,v0,v8\n")
 B("full p2 body asm (ld ar exp cv)", LD "vfsub.vv v4,v4,v16\n vfsub.vv v24,v24,v16\n" EXP2 "vfadd.vv v12,v12,v4\n vfadd.vv v20,v20,v24\n vfmul.vf v8,v4,fa5\n vfmul.vf v4,v24,fa5\n" CV)
 return 0; }
