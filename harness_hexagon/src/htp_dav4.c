/* htp: DA-V2 head passes of the htp-qnn252 round-4 DA-V2 agent (dav4) for the opt-in fp16 HMX plan variant
 * (HTP_F16HMX=1); run at the end of htp_fuse16, after htp_fuse_tf. Each pass is off with its own HTP_DAV4_NO<PASS>=1.
 *
 *   s2d    generic MBH_CONV16 with SH = SW = 2 (the DPT reassemble stride-2 3x3 conv): the input is dealt once into four
 *          space-to-depth planes per channel laid out with the slab row stride and zero margins, the X^T pack reads them
 *          in place (no per-(ic, kh, phase) slab UDMA); conv16 ip[19] bit 0. Same X^T values for every kept pixel:
 *          byte-identical. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "htp.h"

static int d4_noenv(const char *k) { return getenv(k) && atoi(getenv(k)); }

static int pass_s2d(htp_graph *G)
{
    int n = 0;
    for (int i = 0; i < G->g.n_ops; i++) {
        mbh_op *t = &G->tab[i];
        if (G->oi[i].npu != 1 || t->kind != MBH_CONV16 || t->ip[20] || t->ip[9] != 2 || t->ip[10] != 2 || t->ip[13] != 1) continue;
        t->ip[19] |= 1 | (getenv("HTP_DAV4_DBG") ? atoi(getenv("HTP_DAV4_DBG")) << 1 : 0);   /* debug bits 1.. */
        n++;
    }
    return n;
}

int htp_fuse_dav4(htp_graph *G)
{
    const int ns = d4_noenv("HTP_DAV4_NOS2D") ? 0 : pass_s2d(G);
    printf("HTP_FUSE_DAV4 %s s2d=%d\n", G->tag, ns);
    return ns;
}
