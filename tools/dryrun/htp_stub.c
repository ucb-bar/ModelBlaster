/* Dry-run stubs for the Hexagon SDK host libraries (libcdsprpc: rpcmem, fastrpc, dspqueue, the qaic mbhtp stub).
 * tools/dryrun builds harness_hexagon/src's host runtime on x86 with these so that htp_prepare's decisions (which
 * ops go to the NPU, which fall back to the CPU reference, fusions, op-table parameters, arena size) can be computed
 * without a board or the SDK. Nothing here talks to a DSP: rpcmem buffers are lazily committed anonymous mappings,
 * mapping calls succeed, and the control calls report "not available". */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "remote.h"
#include "rpcmem.h"
#include "dspqueue.h"
#include "mbhtp.h"

#define NBUF 4096
static struct { void *p; size_t n; } g_buf[NBUF];

void rpcmem_init(void) {}
void *rpcmem_alloc(int heapid, uint32_t flags, int size)
{
    (void)heapid; (void)flags;
    if (size <= 0) return NULL;
    void *p = mmap(NULL, (size_t)size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) return NULL;
    for (int i = 0; i < NBUF; i++) if (!g_buf[i].p) { g_buf[i].p = p; g_buf[i].n = (size_t)size; break; }
    return p;
}
void rpcmem_free(void *po)
{
    for (int i = 0; i < NBUF; i++)
        if (g_buf[i].p == po) { munmap(po, g_buf[i].n); g_buf[i].p = NULL; return; }
}
int rpcmem_to_fd(void *po) { (void)po; return 3; }
int remote_session_control(uint32_t req, void *data, uint32_t datalen) { (void)req; (void)data; (void)datalen; return 0; }
int fastrpc_mmap(int domain, int fd, void *addr, int offset, size_t length, int flags)
{
    (void)domain; (void)fd; (void)addr; (void)offset; (void)length; (void)flags;
    return 0;
}
int mbhtp_open(const char *uri, remote_handle64 *h) { (void)uri; (void)h; return -1; }
int mbhtp_close(remote_handle64 h) { (void)h; return 0; }
int mbhtp_init(remote_handle64 h, int mode, int nw, int64 *info, int n) { (void)h; (void)mode; (void)nw; (void)info; (void)n; return -1; }
int mbhtp_map(remote_handle64 h, int slot, int fd, unsigned int size, int64 *info, int n)
{
    (void)h; (void)fd; (void)size;
    if (n > 0) info[0] = 0x10000000ll * (slot + 1);
    return 0;
}
int mbhtp_unmap(remote_handle64 h, int slot) { (void)h; (void)slot; return 0; }
int mbhtp_dq_start(remote_handle64 h, uint64_t qid) { (void)h; (void)qid; return -1; }
int mbhtp_dq_stop(remote_handle64 h) { (void)h; return 0; }
int mbhtp_run(remote_handle64 h, int slot, unsigned int t, int i0, int i1, int64 *s, int n)
{
    (void)h; (void)slot; (void)t; (void)i0; (void)i1; (void)s; (void)n;
    return -1;
}
int mbhtp_test(remote_handle64 h, int which, const unsigned char *src, int sl, unsigned char *dst, int dl, int64 *st, int n)
{
    (void)h; (void)which; (void)src; (void)sl; (void)dst; (void)dl; (void)st; (void)n;
    return -1;
}
int dspqueue_create(int d, uint32_t f, uint32_t a, uint32_t b, dspqueue_callback_t p, dspqueue_callback_t e, void *c, dspqueue_t *q)
{
    (void)d; (void)f; (void)a; (void)b; (void)p; (void)e; (void)c; (void)q;
    return -1;
}
int dspqueue_close(dspqueue_t q) { (void)q; return 0; }
int dspqueue_export(dspqueue_t q, uint64_t *id) { (void)q; (void)id; return -1; }
int dspqueue_write(dspqueue_t q, uint32_t f, uint32_t nb, struct dspqueue_buffer *b, uint32_t len, const uint8_t *m, uint32_t t)
{
    (void)q; (void)f; (void)nb; (void)b; (void)len; (void)m; (void)t;
    return -1;
}
int dspqueue_write_noblock(dspqueue_t q, uint32_t f, uint32_t nb, struct dspqueue_buffer *b, uint32_t len, const uint8_t *m)
{
    (void)q; (void)f; (void)nb; (void)b; (void)len; (void)m;
    return -1;
}
int dspqueue_read_noblock(dspqueue_t q, uint32_t *f, uint32_t mb, uint32_t *nb, struct dspqueue_buffer *b, uint32_t ml,
                          uint32_t *len, uint8_t *m)
{
    (void)q; (void)f; (void)mb; (void)nb; (void)b; (void)ml; (void)len; (void)m;
    return -1;
}
int dspqueue_write_early_wakeup_noblock(dspqueue_t q, uint32_t us, uint32_t f) { (void)q; (void)us; (void)f; return -1; }
