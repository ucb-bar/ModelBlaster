/* htp cut map (vq-fd-kernels): which op boundaries of a prepared graph are safe preemption points when OTHER graphs may
 * run on the NPU between the two ranges (the walker's op-range groups, PREDECLARE C cut rule).
 *
 * htp_cut_unsafe(G, i) for the boundary before op i (0 < i < n_ops) returns a reason bit set, 0 = safe:
 *   1  CPU: op i - 1 or op i runs on the CPU reference (cuts only between NPU ops)
 *   (fused neighbours are data-safe: a fused op is a no-op, its leader writes the chain's tensors; vq-fd-clip gate:
 *   CLIPSeg with a range per op, interleaved with the student, byte-identical. cutmap prints them as `fused 1`.)
 *   4  DAV4: both neighbours (fused ops skipped) are dav4 VTCM-arena convs (conv16 ip[19] bit 5: a tensor may live in
 *      VTCM across the boundary)
 *   8  Q8ARENA: a q8 VTCM-arena tensor (HTP_Q8X bit 1) is live across the boundary (produced before op i, read at or
 *      after it); HTP_Q8ARENA_CUTS=i keeps such tensors in DDR
 *  16  CNN: the cnn whole-network VTCM image (q8 subkinds >= 32): planes live in VTCM across every op, except before a
 *      format-4 group LOAD (vq-yolo-htp --cuts: SPILL / LOAD / RESTORE at the planner's cut points)
 * WPF weight prefetch and VTCM forwarding are range-scoped on the DSP (mbhtp_pf.c), so they do not make a cut unsafe
 * (a cut only loses their overlap). `htp cutmap PREFIX [IN.bin]` prints CUT lines (after htp_prepare with the process'
 * flags: set the same HTP_* flags as the run). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "htp.h"
#include "htp_q8.h"

extern uint32_t htp_q8_arena_res(htp_graph *G, int i);                   /* src/htp_q8.c */

static int cut_prev_real(htp_graph *G, int i) { while (i >= 0 && G->oi[i].npu == 2) i--; return i; }
static int cut_next_real(htp_graph *G, int i) { while (i < G->g.n_ops && G->oi[i].npu == 2) i++; return i; }
static int cut_dav4(htp_graph *G, int i) { return i >= 0 && i < G->g.n_ops && G->oi[i].npu == 1 && G->tab[i].kind == MBH_CONV16 && (G->tab[i].ip[19] & 32); }

int htp_cut_unsafe(htp_graph *G, int i)
{
    k3_graph *g = &G->g;
    if (i <= 0 || i >= g->n_ops) return 0;
    int r = 0;
    if (!G->oi[i - 1].npu || !G->oi[i].npu) r |= 1;
    if (cut_dav4(G, cut_prev_real(G, i - 1)) && cut_dav4(G, cut_next_real(G, i))) r |= 4;
    if (htp_q8_arena_res(G, i)) r |= 8;
    /* vq-yolo-htp: a format-4 cnn group LOAD (ip[0] 32, ip[6] 2) starts a group whose live planes the previous group
     * spilled and RESTORE brings back if VTCM was taken: the boundary before it is safe */
    const int gload = g->ops[i].kind == K_Q8 && g->ops[i].ip[0] == 32 && g->ops[i].ip[5] == 4 && g->ops[i].ip[6] == 2;
    for (int j = 0; j < g->n_ops && !gload; j++)
        if (g->ops[j].kind == K_Q8 && g->ops[j].ip[0] >= 32) { r |= 16; break; }
    return r;
}

int htp_cmd_cutmap(int argc, char **argv)
{
    char p[3][512];
    snprintf(p[0], sizeof p[0], "%s.plan", argv[2]);
    snprintf(p[1], sizeof p[1], "%s.wblob", argv[2]);
    snprintf(p[2], sizeof p[2], "%s.cblob", argv[2]);
    htp_graph *G = htp_load(p[0], p[1], p[2], "graph");
    htp_prepare(G);
    int ns = 0;
    for (int i = 0; i < G->g.n_ops; i++) {
        const int u = htp_cut_unsafe(G, i);
        if (i > 0) ns += !u;
        printf("CUT %d unsafe %d fused %d kind %s impl %s\n", i, u, i > 0 && (G->oi[i - 1].npu == 2 || G->oi[i].npu == 2), htp_kind_name(G->g.ops[i].kind),
               G->oi[i].npu ? (G->oi[i].impl ? G->oi[i].impl : "?") : "CPU");
    }
    printf("RESULT_CUTMAP ops=%d safe_cuts=%d\n", G->g.n_ops, ns);
    (void)argc;
    return 0;
}
