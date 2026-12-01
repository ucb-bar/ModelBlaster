/* separate TU for the current rvv_x60 per-tensor conv2d_s8 (kbench_s8): its static helpers collide with the copy
 * embedded in the IME file otherwise */
#define MODELBLASTER_RVV_IHWOC_WEIGHTS 1
#define kernel_conv2d_s8 old_conv2d_s8
#include "rvv_x60/rvv_x60_conv2d_s8_rvv_vsmul_vnclip.c"
