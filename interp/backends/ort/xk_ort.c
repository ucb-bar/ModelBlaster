/* xk_ort.c -- ONNX Runtime CPU unit for mb-interp mm (see xk_ort.h). Built with -DXK_ORT against the ORT C API
 * (onnxruntime_c_api.h of ORT 1.32.0, NuGet Microsoft.ML.OnnxRuntime; library = the board venv wheel's libonnxruntime). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "onnxruntime_c_api.h"
#include "xk_ort.h"

static const OrtApi *A;
static OrtEnv *E;
#define OK(x) do { OrtStatus *s_ = (x); if (s_) { fprintf(stderr, "xk_ort: %s: %s\n", #x, A->GetErrorMessage(s_)); A->ReleaseStatus(s_); return NULL; } } while (0)
#define OKI(x) do { OrtStatus *s_ = (x); if (s_) { fprintf(stderr, "xk_ort: %s: %s\n", #x, A->GetErrorMessage(s_)); A->ReleaseStatus(s_); return 1; } } while (0)

struct xk_ort {
    OrtSession *s; OrtValue *in; OrtValue *out[8]; float *x; int64_t shp[8]; size_t rank;
    char *in_name; char *out_name[8]; size_t nout;
};

xk_ort *xk_ort_load(const char *onnx, const char *input)
{
    if (!A) {
        A = OrtGetApiBase()->GetApi(ORT_API_VERSION);
        if (!A) { fprintf(stderr, "xk_ort: ORT API %d not available\n", ORT_API_VERSION); return NULL; }
        OK(A->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "mb-interp mm", &E));
    }
    xk_ort *o = calloc(1, sizeof *o);
    OrtSessionOptions *so; OK(A->CreateSessionOptions(&so));      /* defaults: no thread / affinity settings */
    OK(A->CreateSession(E, onnx, so, &o->s));
    A->ReleaseSessionOptions(so);
    OrtAllocator *al; OK(A->GetAllocatorWithDefaultOptions(&al));
    char *nm; OK(A->SessionGetInputName(o->s, 0, al, &nm)); o->in_name = strdup(nm); al->Free(al, nm);
    OK(A->SessionGetOutputCount(o->s, &o->nout));
    if (o->nout > 8) o->nout = 8;
    for (size_t i = 0; i < o->nout; i++) { OK(A->SessionGetOutputName(o->s, i, al, &nm)); o->out_name[i] = strdup(nm); al->Free(al, nm); }
    OrtTypeInfo *ti; OK(A->SessionGetInputTypeInfo(o->s, 0, &ti));
    const OrtTensorTypeAndShapeInfo *tsi; OK(A->CastTypeInfoToTensorInfo(ti, &tsi));
    OK(A->GetDimensionsCount(tsi, &o->rank)); OK(A->GetDimensions(tsi, o->shp, o->rank));
    A->ReleaseTypeInfo(ti);
    size_t n = 1; for (size_t i = 0; i < o->rank; i++) { if (o->shp[i] < 1) o->shp[i] = 1; n *= (size_t)o->shp[i]; }
    FILE *f = fopen(input, "rb"); if (!f) { fprintf(stderr, "xk_ort: cannot read %s\n", input); return NULL; }
    o->x = malloc(n * 4); size_t got = fread(o->x, 4, n, f); fclose(f);
    if (got != n) { fprintf(stderr, "xk_ort: %s has %zu floats, model wants %zu\n", input, got, n); return NULL; }
    OrtMemoryInfo *mi; OK(A->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mi));
    OK(A->CreateTensorWithDataAsOrtValue(mi, o->x, n * 4, o->shp, o->rank, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &o->in));
    A->ReleaseMemoryInfo(mi);
    return o;
}

int xk_ort_exec(xk_ort *o)
{
    for (size_t i = 0; i < o->nout; i++) if (o->out[i]) { A->ReleaseValue(o->out[i]); o->out[i] = NULL; }
    const char *in_n[1] = {o->in_name};
    const OrtValue *in_v[1] = {o->in};
    OKI(A->Run(o->s, NULL, in_n, in_v, 1, (const char *const *)o->out_name, o->nout, o->out));
    return 0;
}

const float *xk_ort_out(xk_ort *o, int i, long *n)
{
    if (i < 0 || (size_t)i >= o->nout || !o->out[i]) return NULL;
    OrtTensorTypeAndShapeInfo *t; if (A->GetTensorTypeAndShape(o->out[i], &t)) return NULL;
    size_t c = 0; A->GetTensorShapeElementCount(t, &c); A->ReleaseTensorTypeAndShapeInfo(t);
    float *p = NULL; if (A->GetTensorMutableData(o->out[i], (void **)&p)) return NULL;
    *n = (long)c; return p;
}
