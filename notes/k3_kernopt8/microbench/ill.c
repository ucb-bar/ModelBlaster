#include <stdio.h>
#include <stdlib.h>
#include <signal.h>
#include <setjmp.h>
#include <stdint.h>
__asm__(".macro k3_vmadot_s8 vd, vs1, vs2\n .word (0x2b | (\\vd<<7) | (3<<12) | (\\vs1<<15) | (\\vs2<<20) | (0x71<<25))\n.endm\n"
        ".irp n,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n .set v\\n, \\n\n.endr\n");
static sigjmp_buf jb; static void h(int s){ siglongjmp(jb,1); }
static int8_t buf[256] __attribute__((aligned(64)));
#define T(name, body) do { if (!sigsetjmp(jb,1)) { __asm__ volatile("vsetivli zero, 16, e32, m2, ta, ma\n vmv.v.i v8, 0\n vsetvli t0, zero, e8, m1, ta, ma\n" body ::"r"(buf):"t0","v0","v1","v2","v3","v4","v8","v9","memory"); printf("%-30s OK\n", name);} else printf("%-30s SIGILL\n", name); } while(0)
int main(){ signal(SIGILL,h);
 T("vle8 m1 v0", "vle8.v v0, (%0)\n");
 T("vmadot v8,v2,v4", "k3_vmadot_s8 v8, v2, v4\n");
 T("vmadot v8,v2,v0 (vs2=v0)", "k3_vmadot_s8 v8, v2, v0\n");
 T("vmadot v8,v2,v1 (vs2=v1)", "k3_vmadot_s8 v8, v2, v1\n");
 T("vmadot v8,v0,v4 (vs1=v0)", "k3_vmadot_s8 v8, v0, v4\n");
 T("vmadot v8,v1,v4 (vs1=v1)", "k3_vmadot_s8 v8, v1, v4\n");
 T("vmadot v8,v3,v4", "k3_vmadot_s8 v8, v3, v4\n");
 T("vmadot v8,v2,v5 ", "k3_vmadot_s8 v8, v2, v5\n");
 return 0; }
