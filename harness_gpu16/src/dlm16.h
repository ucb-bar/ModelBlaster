/* dlm16.h: the DiffuseLoco student on the Adreno 623 (harness_gpu16): one persistent fp16 OpenCL launch per eps step
 * (dlm_step) or per 50 Hz action (dlm_action: all DDPM steps + the htp ddpm glue). Blocking calls, one context + in-order
 * queue per handle; not thread-safe per handle. Link: dlm16_rt.c (+ build/dlm16_cl.h) -lOpenCL -lm. */
#ifndef DLM16_H
#define DLM16_H
typedef struct dlm16_ctx dlm16_ctx;
dlm16_ctx *dlm16_open(const char *weights, const char *build_opts);       /* NULL on failure (message on stderr) */
void dlm16_close(dlm16_ctx *C);
/* one eps step: x [192], temb [256], cond [360] -> eps [192] (fp32); returns 0 */
int dlm16_step(dlm16_ctx *C, const float *x, const float *temb, const float *cond, float *eps);
void dlm16_step_enqueue(dlm16_ctx *C, const float *x, const float *temb, const float *cond);   /* no read, no wait */
void dlm16_finish(dlm16_ctx *C);
/* DDPM schedule (rows t, c1..c5, as in sched_5.bin) and the timestep-embedding table [nt][256] */
int dlm16_set_sched(dlm16_ctx *C, const double *sch, int steps, const float *temb, int nt);
/* one action: window record cond [360] | x [192] | noise [steps][192] -> final x [192] */
int dlm16_action(dlm16_ctx *C, const float *win, float *xout);
/* the same in step ranges (one launch per range; x stays on the device between ranges): begin = upload the window,
 * the next run starts from its x; run = steps s0 .. s1-1, x after step s1-1 -> xout */
void dlm16_action_begin(dlm16_ctx *C, const float *win);
int dlm16_action_run(dlm16_ctx *C, int s0, int s1, float *xout);
double dlm16_last_kernel_ms(dlm16_ctx *C);     /* event START..END of the last launch */
int dlm16_gen(dlm16_ctx *C);                   /* device barrier counter after the last blocking call */
double dlm16_now_ms(void);
void dlm16_last_event_ms(dlm16_ctx *C, double *q2s, double *s2st, double *run);
double dlm16_step_variant(dlm16_ctx *C, int mode);   /* timing study: 0 blocking read, 1 flush + spin, 2 finish */
void dlm16_set_stop(dlm16_ctx *C, int stop);   /* profiler: dlm_step returns after phase `stop` (0 = all) */
int dlm16_max_spins(dlm16_ctx *C);             /* persistent path: the longest device-barrier wait so far (spins) */
void dlm16_spin_stats(dlm16_ctx *C, int *timeouts, int *maxspins);   /* device barrier: timeouts, max spins so far */
#endif
