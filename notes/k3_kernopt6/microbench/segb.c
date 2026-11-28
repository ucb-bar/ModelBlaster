/* segb CPU MHZ: A100 cost of e32 segment loads / stores (8 fields, vl 8) and m4 slides, cycles per op */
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
#define REP 100000
#define B(name, vt, body, nop) { __asm__ volatile("vsetivli zero,8," vt ",ta,ma" ::: "memory"); \
  double t0=now(); for(long r=0;r<REP;r++) __asm__ volatile(body ::"r"(buf),"r"(buf+256):"v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15","v16","v24","memory"); \
  double c=(now()-t0)/REP*1e9*mhz/1000/(nop); printf("%-44s %7.1f cyc/op\n", name, c); }
int main(int argc,char**argv){ int cpu=atoi(argv[1]); double mhz=atof(argv[2]);
 if(cpu>=8){char b[32];int fd=open("/proc/set_ai_thread",O_WRONLY);int l=snprintf(b,32,"%ld\n",(long)syscall(SYS_gettid));if(fd<0||write(fd,b,l)!=l){perror("ai");exit(2);}close(fd);}
 cpu_set_t cs;CPU_ZERO(&cs);CPU_SET(cpu,&cs);if(sched_setaffinity(0,sizeof cs,&cs)){perror("aff");exit(3);} sched_yield();
 for(int i=0;i<1024;i++)buf[i]=1.0f+i*1e-3f;
 B("vlseg8e32 vl8 m1", "e32,m1", "vlseg8e32.v v0,(%0)\n vlseg8e32.v v8,(%0)\n", 2)
 B("vsseg8e32 vl8 m1", "e32,m1", "vsseg8e32.v v0,(%1)\n vsseg8e32.v v8,(%1)\n", 2)
 B("vlse32 stride32 vl8", "e32,m1", "li t0,32\n vlse32.v v0,(%0),t0\n vlse32.v v1,(%0),t0\n", 2)
 B("vfadd m1 vl8", "e32,m1", "vfadd.vv v0,v1,v2\n vfadd.vv v3,v1,v2\n", 2)
 B("vfrdiv m1 vl8", "e32,m1", "vfrdiv.vf v0,v1,fa0\n vfrdiv.vf v3,v1,fa0\n", 2)
 B("vse32 m4 vl128 + vlseg8 x2 (same lines)", "e32,m1", "vsetvli t0,zero,e32,m4,ta,ma\n vse32.v v16,(%1)\n vsetivli zero,8,e32,m1,ta,ma\n vlseg8e32.v v0,(%1)\n addi t1,%1,256\n vlseg8e32.v v8,(t1)\n", 1)
 B("vslidedown.vx m4 vl128", "e32,m4", "vsetvli t0,zero,e32,m4,ta,ma\n li t1,9\n vslidedown.vx v0,v16,t1\n vslidedown.vx v4,v16,t1\n", 2)
 B("vslidedown.vx m4 vl8", "e32,m4", "li t1,9\n vslidedown.vx v0,v16,t1\n vslidedown.vx v4,v16,t1\n", 2)
 B("vfadd m4 vl8", "e32,m4", "vfadd.vv v0,v16,v24\n vfadd.vv v4,v16,v24\n", 2)
 B("vrgather.vv m1 vl8", "e32,m1", "vrgather.vv v0,v1,v2\n vrgather.vv v3,v1,v2\n", 2)
 return 0; }
