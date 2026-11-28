/* aidalloc N BYTES: map up to N /dev/ai_dma buffers of BYTES (kmalloc, physically contiguous), touch, report, unmap */
#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <string.h>
#include <time.h>
int main(int argc, char **argv) {
  int n = atoi(argv[1]); size_t b = atol(argv[2]); void *p[512]; int fd[512], k = 0;
  struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
  for (; k < n && k < 512; k++) { fd[k] = open("/dev/ai_dma", O_RDWR); if (fd[k] < 0) break;
    p[k] = mmap(NULL, b, PROT_READ | PROT_WRITE, MAP_SHARED, fd[k], 0); if (p[k] == MAP_FAILED) { close(fd[k]); break; } memset(p[k], 1, b); }
  clock_gettime(CLOCK_MONOTONIC, &t1);
  printf("RES aidalloc mapped=%d of %d bytes=%zu total_MB=%.0f ms=%.1f\n", k, n, b, k * (double)b / 1e6, (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6);
  for (int i = 0; i < k; i++) { munmap(p[i], b); close(fd[i]); }
  return 0; }
