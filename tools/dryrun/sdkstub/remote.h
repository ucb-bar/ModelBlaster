/* Dry-run stub (tools/dryrun): the declarations of the Hexagon SDK's remote.h that harness_hexagon/src uses.
 * Written from the call sites, not copied from the SDK. No device access: see ../htp_stub.c. */
#ifndef MB_DRYRUN_REMOTE_H
#define MB_DRYRUN_REMOTE_H
#include <stdint.h>
#include <stddef.h>
typedef int64_t int64;
typedef uint64_t remote_handle64;
#define CDSP_DOMAIN_ID 3
#define DSPRPC_CONTROL_UNSIGNED_MODULE 2
#define FASTRPC_MAP_FD 2
struct remote_rpc_control_unsigned_module { int domain; int enable; };
int remote_session_control(uint32_t req, void *data, uint32_t datalen);
int fastrpc_mmap(int domain, int fd, void *addr, int offset, size_t length, int flags);
#endif
