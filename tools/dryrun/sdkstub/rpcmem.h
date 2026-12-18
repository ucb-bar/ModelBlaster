/* Dry-run stub (tools/dryrun): rpcmem declarations used by harness_hexagon/src. */
#ifndef MB_DRYRUN_RPCMEM_H
#define MB_DRYRUN_RPCMEM_H
#include <stdint.h>
#define RPCMEM_HEAP_ID_SYSTEM 25
#define RPCMEM_DEFAULT_FLAGS 1
void rpcmem_init(void);
void *rpcmem_alloc(int heapid, uint32_t flags, int size);
void rpcmem_free(void *po);
int rpcmem_to_fd(void *po);
#endif
