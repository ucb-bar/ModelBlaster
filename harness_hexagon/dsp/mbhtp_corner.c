/* power-pareto B1: fixed DCVS voltage corners for the NPU clock as a planner knob (opt-in build: MBHTP_DSP_CFLAGS=
 * -DMBH_FIXED_CORNERS; linked only then). Mode 5 TURBO, 6 NOM_PLUS, 7 NOM, 8 SVS_PLUS, 9 SVS: DCVS off, core + bus at the
 * corner, HMX at the matching expanded corner, sleep disabled (as burst mode 1). Same request sequence as the unit-trace
 * build's modes 2-4 (mbhtp_ut.c mbh_ut_power). */
#include "HAP_power.h"
#include <string.h>

int mbh_corner_power(void *ctx, int mode)
{
    static const int core_c[5] = {HAP_DCVS_VCORNER_TURBO, HAP_DCVS_VCORNER_NOM_PLUS, HAP_DCVS_VCORNER_NOM,
                                  HAP_DCVS_VCORNER_SVS_PLUS, HAP_DCVS_VCORNER_SVS};
    static const int hmx_c[5] = {HAP_DCVS_EXP_VCORNER_TUR, HAP_DCVS_EXP_VCORNER_NOM_L1, HAP_DCVS_EXP_VCORNER_NOM,
                                 HAP_DCVS_EXP_VCORNER_SVS_L1, HAP_DCVS_EXP_VCORNER_SVS};
    const int k = mode - 5, core = core_c[k], hmx = hmx_c[k];
    int bad = 0;
    HAP_power_request_t r;
    memset(&r, 0, sizeof r);
    r.type = HAP_power_set_DCVS_v3;
    r.dcvs_v3.set_dcvs_enable = TRUE;
    r.dcvs_v3.dcvs_enable = FALSE;
    r.dcvs_v3.set_bus_params = TRUE;
    r.dcvs_v3.bus_params.min_corner = core;
    r.dcvs_v3.bus_params.max_corner = core;
    r.dcvs_v3.bus_params.target_corner = core;
    r.dcvs_v3.set_core_params = TRUE;
    r.dcvs_v3.core_params.min_corner = core;
    r.dcvs_v3.core_params.max_corner = core;
    r.dcvs_v3.core_params.target_corner = core;
    r.dcvs_v3.set_sleep_disable = TRUE;
    r.dcvs_v3.sleep_disable = TRUE;
    if (HAP_power_set(ctx, &r)) bad |= 32;
    memset(&r, 0, sizeof r);
    r.type = HAP_power_set_HMX_v2;
    r.hmx_v2.set_power = TRUE;
    r.hmx_v2.power_up = TRUE;
    r.hmx_v2.set_clock = TRUE;
    r.hmx_v2.target_corner = hmx;
    r.hmx_v2.min_corner = hmx;
    r.hmx_v2.max_corner = hmx;
    r.hmx_v2.perf_mode = HAP_CLK_PERF_HIGH;
    if (HAP_power_set(ctx, &r)) bad |= 64;
    return bad;
}
