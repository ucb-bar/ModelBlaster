/* compat/k3ir.h -- DEPRECATED compatibility header of the plan interpreter (one release; removed in the next).
 *
 * The plan interpreter was called k3ir: its directory was harness_k3ir, its header k3ir.h, its exported API k3x_* /
 * k3mm_*, and its generic types and runtime functions k3_*. Code that still uses those names can add -I interp/compat
 * and include this header; new code includes core/mb_interp.h and uses the mbpi_ names. The K3 back end's own knobs
 * (k3_attn_*, k3_f16_*, k3_q8*, k3_s8_*, k3_lay_*, k3_opt_*, k3_dc*, BK_*) keep their k3_ names: there k3 names the
 * target. */
#ifndef K3IR_COMPAT_H
#define K3IR_COMPAT_H
#include "mb_interp.h"
/* each old name is guarded, so a command-line -D of an old name (e.g. -Dk3_kind_names=...) still takes precedence */
#ifndef k3_backend
#define k3_backend mbpi_backend
#endif
#ifndef k3_cur_team
#define k3_cur_team mbpi_cur_team
#endif
#ifndef k3_esz
#define k3_esz mbpi_esz
#endif
#ifndef k3_graph
#define k3_graph mbpi_graph
#endif
#ifndef k3_host_ns
#define k3_host_ns mbpi_host_ns
#endif
#ifndef k3_kind_names
#define k3_kind_names mbpi_kind_names
#endif
#ifndef k3_now_ns
#define k3_now_ns mbpi_now_ns
#endif
#ifndef k3_op
#define k3_op mbpi_op
#endif
#ifndef k3_parallel
#define k3_parallel mbpi_parallel
#endif
#ifndef k3_pool
#define k3_pool mbpi_pool
#endif
#ifndef k3_pool2_mode
#define k3_pool2_mode mbpi_pool2_mode
#endif
#ifndef k3_pool2_start
#define k3_pool2_start mbpi_pool2_start
#endif
#ifndef k3_pool_block
#define k3_pool_block mbpi_pool_block
#endif
#ifndef k3_pool_is_static
#define k3_pool_is_static mbpi_pool_is_static
#endif
#ifndef k3_pool_mode
#define k3_pool_mode mbpi_pool_mode
#endif
#ifndef k3_pool_size
#define k3_pool_size mbpi_pool_size
#endif
#ifndef k3_pool_start
#define k3_pool_start mbpi_pool_start
#endif
#ifndef k3_pool_stop
#define k3_pool_stop mbpi_pool_stop
#endif
#ifndef k3_prep
#define k3_prep mbpi_prep
#endif
#ifndef k3_ptr
#define k3_ptr mbpi_ptr
#endif
#ifndef k3_range_fn
#define k3_range_fn mbpi_range_fn
#endif
#ifndef k3_ref_run
#define k3_ref_run mbpi_ref_run
#endif
#ifndef k3_remote
#define k3_remote mbpi_remote
#endif
#ifndef k3_rowinv
#define k3_rowinv mbpi_rowinv
#endif
#ifndef k3_rowinv_apply
#define k3_rowinv_apply mbpi_rowinv_apply
#endif
#ifndef k3_rowinv_counts
#define k3_rowinv_counts mbpi_rowinv_counts
#endif
#ifndef k3_rowinv_plan
#define k3_rowinv_plan mbpi_rowinv_plan
#endif
#ifndef k3_tensor
#define k3_tensor mbpi_tensor
#endif
#ifndef k3mm_main
#define k3mm_main mbpi_mm_main
#endif
#ifndef k3mm_team_parallel
#define k3mm_team_parallel mbpi_team_parallel
#endif
#ifndef k3mm_team_size
#define k3mm_team_size mbpi_team_size
#endif
#ifndef k3mm_team_static
#define k3mm_team_static mbpi_team_static
#endif
#ifndef k3x_argval
#define k3x_argval mbpi_argval
#endif
#ifndef k3x_load_graph
#define k3x_load_graph mbpi_load_graph
#endif
#ifndef k3x_parse_cpus
#define k3x_parse_cpus mbpi_parse_cpus
#endif
#ifndef k3x_periodic_hook
#define k3x_periodic_hook mbpi_periodic_hook
#endif
#ifndef k3x_prepare
#define k3x_prepare mbpi_prepare
#endif
#ifndef k3x_read_file
#define k3x_read_file mbpi_read_file
#endif
#ifndef k3x_run_op_timed
#define k3x_run_op_timed mbpi_run_op_timed
#endif
#ifndef k3x_run_ops
#define k3x_run_ops mbpi_run_ops
#endif
#ifndef k3x_setup_flags
#define k3x_setup_flags mbpi_setup_flags
#endif
#endif
