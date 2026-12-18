/* mb_htp_dry: the HTP backend's preparation (harness_hexagon/src/htp_rt.c htp_load + htp_prepare, unchanged) run on
 * x86 against the stubs in htp_stub.c, so the placement of a plan can be read without the board or the SDK.
 *
 *   mb_htp_dry P.plan P.wblob P.cblob [--tag TAG] [--json OUT.json]
 *
 * The same environment variables as the board runtime select the variant (HTP_F16HMX=1, HTP_SDPA_HMX=1, ...).
 * Output JSON: per op the placement (npu = NPU kernel, cpu = reference fallback, fused = computed inside another
 * op), the implementation name, the MAC / byte estimates of htp_opinfo and the op-table record (mbh_op: kind,
 * flags, ip[], fp[]) that the DSP would receive; per graph the arena size, the fallback count and the prefetch
 * ring word. Exit status 0 when preparation finished. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "htp.h"

extern const char *k3_kind_names[];

static const char *argval(int argc, char **argv, const char *k, const char *def)
{
    for (int i = 1; i + 1 < argc; i++)
        if (!strcmp(argv[i], k)) return argv[i + 1];
    return def;
}

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: %s P.plan P.wblob P.cblob [--tag TAG] [--json OUT]\n", argv[0]);
        return 2;
    }
    const char *tag = argval(argc, argv, "--tag", "g");
    const char *jp = argval(argc, argv, "--json", NULL);
    htp_graph *G = htp_load(argv[1], argv[2], argv[3], tag);
    htp_prepare(G);
    FILE *f = jp ? fopen(jp, "w") : stdout;
    if (!f) { perror(jp); return 1; }
    k3_graph *g = &G->g;
    fprintf(f, "{\"backend\": \"htp\", \"tag\": \"%s\", \"n_ops\": %d, \"arena_bytes\": %zu, \"cpu_ops\": %d, "
               "\"wpf_word\": %u, \"tf_size\": %u, \"ops\": [\n", G->tag, g->n_ops, G->asize, G->nfallback, G->wpf_kb,
            G->tf_size);
    for (int i = 0; i < g->n_ops; i++) {
        const htp_opinfo *o = &G->oi[i];
        const mbh_op *t = &G->tab[i];
        const char *pl = o->npu == 1 ? "npu" : o->npu == 2 ? "fused" : "cpu";
        fprintf(f, " {\"i\": %d, \"kind\": \"%s\", \"place\": \"%s\", \"impl\": \"%s\", \"macs\": %.0f, \"bytes\": %.0f, "
                   "\"tab\": {\"kind\": %u, \"flags\": %u, \"M\": %d, \"K\": %d, \"N\": %d, \"ip\": [",
                i, htp_kind_name(g->ops[i].kind), pl, o->impl ? o->impl : "", o->macs, o->bytes, t->kind, t->flags, t->M,
                t->K, t->N);
        for (int j = 0; j < 24; j++) fprintf(f, "%s%d", j ? ", " : "", t->ip[j]);
        fprintf(f, "], \"fp\": [");
        for (int j = 0; j < 8; j++) fprintf(f, "%s%.9g", j ? ", " : "", (double)t->fp[j]);
        fprintf(f, "]}}%s\n", i + 1 < g->n_ops ? "," : "");
    }
    fprintf(f, "]}\n");
    if (jp) fclose(f);
    return 0;
}
