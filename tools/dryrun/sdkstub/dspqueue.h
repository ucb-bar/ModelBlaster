/* Dry-run stub (tools/dryrun): dspqueue declarations used by harness_hexagon/src. */
#ifndef MB_DRYRUN_DSPQUEUE_H
#define MB_DRYRUN_DSPQUEUE_H
#include <stdint.h>
#define AEE_EWOULDBLOCK 0x0000000f
typedef struct dspqueue *dspqueue_t;
struct dspqueue_buffer { uint32_t fd, size, offset, flags; void *ptr; };
typedef void (*dspqueue_callback_t)(dspqueue_t q, int error, void *context);
int dspqueue_create(int domain, uint32_t flags, uint32_t req_size, uint32_t resp_size, dspqueue_callback_t pcb,
                    dspqueue_callback_t ecb, void *ctx, dspqueue_t *q);
int dspqueue_close(dspqueue_t q);
int dspqueue_export(dspqueue_t q, uint64_t *id);
int dspqueue_write(dspqueue_t q, uint32_t flags, uint32_t nb, struct dspqueue_buffer *b, uint32_t len,
                   const uint8_t *msg, uint32_t timeout_us);
int dspqueue_write_noblock(dspqueue_t q, uint32_t flags, uint32_t nb, struct dspqueue_buffer *b, uint32_t len,
                           const uint8_t *msg);
int dspqueue_read_noblock(dspqueue_t q, uint32_t *flags, uint32_t maxb, uint32_t *nb, struct dspqueue_buffer *b,
                          uint32_t maxlen, uint32_t *len, uint8_t *msg);
int dspqueue_write_early_wakeup_noblock(dspqueue_t q, uint32_t wakeup_us, uint32_t flags);
#endif
