/* Copied unchanged (below this line) from ModelBlaster ventuno-xpurt 7d6cb6b5 harness_k3ir/src for the ovh probe. */
/* xk_qnn.c -- QNN context graphs as a kernel kind (see xk_qnn.h). Follows the VENTUNO runner (vqrun.cpp):
 * same power vote, same RAW float client buffers, graph 0 of each context binary. */
#define _GNU_SOURCE
#include "xk_qnn.h"

#include <dlfcn.h>
#include <stdbool.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "QnnInterface.h"
#include "QnnTypes.h"
#include "QnnContext.h"
#include "System/QnnSystemInterface.h"
#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpPerfInfrastructure.h"

struct xk_qnn_be {
    QNN_INTERFACE_VER_TYPE q;
    QNN_SYSTEM_INTERFACE_VER_TYPE sq;
    Qnn_BackendHandle_t bk;
    Qnn_DeviceHandle_t dev;
    int htp;
    char lib[128];
};

struct xk_qnn_graph {
    xk_qnn_be *be;
    Qnn_ContextHandle_t ctx;
    Qnn_GraphHandle_t gh;
    char name[128];
    int nio[2];
    Qnn_Tensor_t *io[2];
    double load_ms;
};

static double now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

#define XCHK(x, msg)                                                                      \
    do {                                                                                  \
        Qnn_ErrorHandle_t _e = (x);                                                       \
        if (_e != QNN_SUCCESS) {                                                          \
            fprintf(stderr, "xk_qnn: %s failed: %lu\n", msg, (unsigned long)_e);         \
            return NULL;                                                                  \
        }                                                                                 \
    } while (0)

static size_t dtsize(Qnn_DataType_t d)
{
    switch (d) {
    case QNN_DATATYPE_FLOAT_32: case QNN_DATATYPE_INT_32: case QNN_DATATYPE_UINT_32: return 4;
    case QNN_DATATYPE_FLOAT_16: case QNN_DATATYPE_INT_16: case QNN_DATATYPE_UINT_16:
    case QNN_DATATYPE_UFIXED_POINT_16: case QNN_DATATYPE_SFIXED_POINT_16: return 2;
    case QNN_DATATYPE_INT_64: case QNN_DATATYPE_UINT_64: return 8;
    default: return 1;
    }
}
static size_t tbytes(const Qnn_Tensor_t *t)
{
    size_t n = dtsize(t->v1.dataType);
    for (uint32_t i = 0; i < t->v1.rank; i++) n *= t->v1.dimensions[i];
    return n;
}
static Qnn_Tensor_t xk_clone(const Qnn_Tensor_t *s)
{
    Qnn_Tensor_t t = *s;
    t.v1.dimensions = malloc(sizeof(uint32_t) * (s->v1.rank ? s->v1.rank : 1));
    memcpy(t.v1.dimensions, s->v1.dimensions, s->v1.rank * sizeof(uint32_t));
    t.v1.name = strdup(s->v1.name);
    if (t.version == QNN_TENSOR_VERSION_2) {
        t.v2.isDynamicDimensions = NULL;
        Qnn_SparseParams_t sp = QNN_SPARSE_PARAMS_INIT;
        t.v2.sparseParams = sp;
    }
    t.v1.memType = QNN_TENSORMEMTYPE_RAW;
    t.v1.clientBuf.data = NULL;
    t.v1.clientBuf.dataSize = 0;
    return t;
}

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;

xk_qnn_be *xk_qnn_open(const char *lib, const char *perf, int poll_us)
{
    xk_qnn_be *b = calloc(1, sizeof *b);
    snprintf(b->lib, sizeof b->lib, "%s", lib);
    void *hb = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
    if (!hb) { fprintf(stderr, "xk_qnn: %s\n", dlerror()); return NULL; }
    void *hs = dlopen("libQnnSystem.so", RTLD_NOW | RTLD_LOCAL);
    if (!hs) { fprintf(stderr, "xk_qnn: %s\n", dlerror()); return NULL; }
    Qnn_ErrorHandle_t (*getp)(const QnnInterface_t ***, uint32_t *) =
        (Qnn_ErrorHandle_t(*)(const QnnInterface_t ***, uint32_t *))dlsym(hb, "QnnInterface_getProviders");
    Qnn_ErrorHandle_t (*gets)(const QnnSystemInterface_t ***, uint32_t *) =
        (Qnn_ErrorHandle_t(*)(const QnnSystemInterface_t ***, uint32_t *))dlsym(hs, "QnnSystemInterface_getProviders");
    if (!getp || !gets) { fprintf(stderr, "xk_qnn: providers not found\n"); return NULL; }
    const QnnInterface_t **pl;
    uint32_t np;
    XCHK(getp(&pl, &np), "getProviders");
    b->q = pl[0]->QNN_INTERFACE_VER_NAME;
    const QnnSystemInterface_t **sl;
    uint32_t ns;
    XCHK(gets(&sl, &ns), "sys getProviders");
    b->sq = sl[0]->QNN_SYSTEM_INTERFACE_VER_NAME;
    XCHK(b->q.backendCreate(NULL, NULL, &b->bk), "backendCreate");
    b->htp = strstr(lib, "Htp") != NULL;
    if (b->q.deviceCreate && b->q.deviceCreate(NULL, NULL, &b->dev) != QNN_SUCCESS) b->dev = NULL;
    if (b->htp && perf && strcmp(perf, "default")) {
        QnnDevice_Infrastructure_t inf = NULL;
        XCHK(b->q.deviceGetInfrastructure(&inf), "getInfrastructure");
        QnnHtpDevice_Infrastructure_t *hi = (QnnHtpDevice_Infrastructure_t *)inf;
        uint32_t pcid = 0;
        XCHK(hi->perfInfra.createPowerConfigId(0, 0, &pcid), "createPowerConfigId");
        QnnHtpPerfInfrastructure_PowerConfig_t c = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
        c.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
        c.dcvsV3Config.contextId = pcid;
        c.dcvsV3Config.setDcvsEnable = 1;
        c.dcvsV3Config.dcvsEnable = 0;
        c.dcvsV3Config.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
        c.dcvsV3Config.setSleepLatency = 1;
        c.dcvsV3Config.sleepLatency = 40;
        c.dcvsV3Config.setSleepDisable = 1;
        c.dcvsV3Config.sleepDisable = 1;
        c.dcvsV3Config.setBusParams = 1;
        c.dcvsV3Config.setCoreParams = 1;
        int vc = !strcmp(perf, "burst") ? DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER : DCVS_VOLTAGE_VCORNER_TURBO;
        c.dcvsV3Config.busVoltageCornerMin = c.dcvsV3Config.busVoltageCornerTarget = c.dcvsV3Config.busVoltageCornerMax = vc;
        c.dcvsV3Config.coreVoltageCornerMin = c.dcvsV3Config.coreVoltageCornerTarget = c.dcvsV3Config.coreVoltageCornerMax = vc;
        QnnHtpPerfInfrastructure_PowerConfig_t r = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
        r.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
        r.rpcControlLatencyConfig = 100;
        QnnHtpPerfInfrastructure_PowerConfig_t p = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
        p.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME;
        p.rpcPollingTimeConfig = (uint32_t)poll_us;
        const QnnHtpPerfInfrastructure_PowerConfig_t *cs[] = {&c, &r, &p, NULL};
        XCHK(hi->perfInfra.setPowerConfig(pcid, cs), "setPowerConfig");
    }
    return b;
}

static void *read_all(const char *p, size_t *n)
{
    FILE *f = fopen(p, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *d = malloc((size_t)sz);
    if (fread(d, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(d); return NULL; }
    fclose(f);
    *n = (size_t)sz;
    return d;
}

xk_qnn_graph *xk_qnn_load(xk_qnn_be *b, const char *path, int prio)
{
    if (!b) return NULL;
    pthread_mutex_lock(&g_mu);
    xk_qnn_graph *g = calloc(1, sizeof *g);
    g->be = b;
    const double t0 = now_ms();
    size_t n = 0;
    void *bin = read_all(path, &n);
    if (!bin) { fprintf(stderr, "xk_qnn: cannot read %s\n", path); pthread_mutex_unlock(&g_mu); return NULL; }
    QnnSystemContext_Handle_t sc;
    if (b->sq.systemContextCreate(&sc) != QNN_SUCCESS) { pthread_mutex_unlock(&g_mu); return NULL; }
    const QnnSystemContext_BinaryInfo_t *bi = NULL;
    Qnn_ContextBinarySize_t bis = 0;
    if (b->sq.systemContextGetBinaryInfo(sc, bin, n, &bi, &bis) != QNN_SUCCESS) {
        fprintf(stderr, "xk_qnn: getBinaryInfo %s\n", path);
        pthread_mutex_unlock(&g_mu);
        return NULL;
    }
    uint32_t ng;
    QnnSystemContext_GraphInfo_t *gs;
    if (bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) { ng = bi->contextBinaryInfoV1.numGraphs; gs = bi->contextBinaryInfoV1.graphs; }
    else if (bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) { ng = bi->contextBinaryInfoV2.numGraphs; gs = bi->contextBinaryInfoV2.graphs; }
    else { ng = bi->contextBinaryInfoV3.numGraphs; gs = bi->contextBinaryInfoV3.graphs; }
    if (ng < 1) { fprintf(stderr, "xk_qnn: no graphs in %s\n", path); pthread_mutex_unlock(&g_mu); return NULL; }
    const QnnSystemContext_GraphInfoV1_t *g0 = &gs[0].graphInfoV1;
    snprintf(g->name, sizeof g->name, "%s", g0->graphName);
    g->nio[0] = (int)g0->numGraphInputs;
    g->nio[1] = (int)g0->numGraphOutputs;
    for (int o = 0; o < 2; o++) {
        g->io[o] = calloc((size_t)g->nio[o] + 1, sizeof(Qnn_Tensor_t));
        for (int i = 0; i < g->nio[o]; i++) g->io[o][i] = xk_clone(o ? &g0->graphOutputs[i] : &g0->graphInputs[i]);
    }
    QnnContext_Config_t pc = QNN_CONTEXT_CONFIG_INIT;
    const QnnContext_Config_t *cfg[2] = {NULL, NULL};
    if (prio >= 0) {
        pc.option = QNN_CONTEXT_CONFIG_OPTION_PRIORITY;
        pc.priority = (Qnn_Priority_t)prio;
        cfg[0] = &pc;
    }
    Qnn_ErrorHandle_t e = b->q.contextCreateFromBinary(b->bk, b->dev, prio >= 0 ? cfg : NULL, bin, n, &g->ctx, NULL);
    if (e != QNN_SUCCESS) {
        fprintf(stderr, "xk_qnn: contextCreateFromBinary %s: %lu\n", path, (unsigned long)e);
        pthread_mutex_unlock(&g_mu);
        return NULL;
    }
    e = b->q.graphRetrieve(g->ctx, g->name, &g->gh);
    if (e != QNN_SUCCESS) { fprintf(stderr, "xk_qnn: graphRetrieve %s\n", g->name); pthread_mutex_unlock(&g_mu); return NULL; }
    b->sq.systemContextFree(sc);
    free(bin);
    g->load_ms = now_ms() - t0;
    pthread_mutex_unlock(&g_mu);
    return g;
}

int xk_qnn_nio(const xk_qnn_graph *g, int out) { return g->nio[out]; }
const char *xk_qnn_io_name(const xk_qnn_graph *g, int out, int i) { return g->io[out][i].v1.name; }
size_t xk_qnn_io_bytes(const xk_qnn_graph *g, int out, int i) { return tbytes(&g->io[out][i]); }
int xk_qnn_io_is_f32(const xk_qnn_graph *g, int out, int i) { return g->io[out][i].v1.dataType == QNN_DATATYPE_FLOAT_32; }
int xk_qnn_io_index(const xk_qnn_graph *g, int out, const char *name)
{
    for (int i = 0; i < g->nio[out]; i++)
        if (!strcmp(g->io[out][i].v1.name, name)) return i;
    return -1;
}
void xk_qnn_bind(xk_qnn_graph *g, int out, int i, void *buf)
{
    g->io[out][i].v1.memType = QNN_TENSORMEMTYPE_RAW;
    g->io[out][i].v1.clientBuf.data = buf;
    g->io[out][i].v1.clientBuf.dataSize = (uint32_t)tbytes(&g->io[out][i]);
}
void *xk_qnn_buf(const xk_qnn_graph *g, int out, int i) { return g->io[out][i].v1.clientBuf.data; }
void xk_qnn_bind_rest(xk_qnn_graph *g)
{
    for (int o = 0; o < 2; o++)
        for (int i = 0; i < g->nio[o]; i++)
            if (!g->io[o][i].v1.clientBuf.data) xk_qnn_bind(g, o, i, calloc(1, tbytes(&g->io[o][i]) + 64));
}
int xk_qnn_exec(xk_qnn_graph *g)
{
    Qnn_ErrorHandle_t e = g->be->q.graphExecute(g->gh, g->io[0], (uint32_t)g->nio[0], g->io[1], (uint32_t)g->nio[1],
                                                NULL, NULL);
    if (e != QNN_SUCCESS) { fprintf(stderr, "xk_qnn: graphExecute %s: %lu\n", g->name, (unsigned long)e); return -1; }
    return 0;
}
double xk_qnn_load_ms(const xk_qnn_graph *g) { return g->load_ms; }
const char *xk_qnn_graph_name(const xk_qnn_graph *g) { return g->name; }
