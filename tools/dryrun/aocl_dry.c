/* mb_aocl_dry: the Adreno backend's preparation (harness_adreno/src aocl_init + aocl_load + aocl_prepare, unchanged)
 * on x86 against the OpenCL stub in cl_stub.c: per-op placement of a plan without the board.
 *
 *   mb_aocl_dry P.plan P.wblob P.cblob [--tag TAG] [--json OUT.json]
 *
 * Environment variables select variants as on the board (AOCL_CONV, AOCL_CNN, AOCL_CPU_KINDS, ...). JSON: per op
 * gpu / cpu / fused, kernel name, flops and bytes (aocl_op), number of kernels; per graph the fallback count. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aocl.h"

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
    setenv("AOCL_NOCACHE", "1", 1);       /* never read or write the board's program cache */
    const char *tag = argval(argc, argv, "--tag", "g");
    const char *jp = argval(argc, argv, "--json", NULL);
    aocl_init();
    aocl_graph *G = aocl_load(argv[1], argv[2], argv[3], tag);
    aocl_prepare(G);
    FILE *f = jp ? fopen(jp, "w") : stdout;
    if (!f) { perror(jp); return 1; }
    k3_graph *g = &G->g;
    fprintf(f, "{\"backend\": \"adreno\", \"tag\": \"%s\", \"n_ops\": %d, \"cpu_ops\": %d, \"ops\": [\n", G->tag, g->n_ops,
            G->nfallback);
    for (int i = 0; i < g->n_ops; i++) {
        const aocl_op *o = &G->ao[i];
        const char *pl = o->gpu == 1 ? "gpu" : o->gpu == 2 ? "fused" : "cpu";
        fprintf(f, " {\"i\": %d, \"kind\": \"%s\", \"place\": \"%s\", \"impl\": \"%s\", \"flops\": %.0f, \"bytes\": %.0f, \"nk\": %d}%s\n",
                i, k3_kind_names[g->ops[i].kind], pl, o->impl ? o->impl : "", o->flops, o->bytes, o->nk,
                i + 1 < g->n_ops ? "," : "");
    }
    fprintf(f, "]}\n");
    if (jp) fclose(f);
    return 0;
}
