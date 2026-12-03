/* Dry-run stub (tools/dryrun): the prototypes qaic generates from harness_hexagon/src/mbhtp.idl. */
#ifndef MB_DRYRUN_MBHTP_H
#define MB_DRYRUN_MBHTP_H
#include "remote.h"
#define mbhtp_URI "file:///libmbhtp_skel.so?mbhtp_skel_handle_invoke&_modver=1.0"
int mbhtp_open(const char *uri, remote_handle64 *h);
int mbhtp_close(remote_handle64 h);
int mbhtp_init(remote_handle64 h, int mode, int nworkers, int64 *info, int infoLen);
int mbhtp_map(remote_handle64 h, int slot, int fd, unsigned int size, int64 *info, int infoLen);
int mbhtp_unmap(remote_handle64 h, int slot);
int mbhtp_dq_start(remote_handle64 h, uint64_t qid);
int mbhtp_dq_stop(remote_handle64 h);
int mbhtp_run(remote_handle64 h, int slot, unsigned int tab_off, int i0, int i1, int64 *stats, int statsLen);
int mbhtp_test(remote_handle64 h, int which, const unsigned char *src, int srcLen, unsigned char *dst, int dstLen,
               int64 *stats, int statsLen);
#endif
