# k1-envelope track D: opt-in int8 numerics for the K1 IME (2026-12-03)

Host-side policy sweeps (int8_mixed walk on garden) and the IR writers of the candidates. Nothing here changes a model's
default policy: every candidate is an int8_mixed policy JSON (pipeline/int8_mixed.py keys: alpha, alpha_by, keep_fp32,
outliers, conv_as_linear) quantized by these scripts with their own calibration set, saved as an IR (SAVE_DIR), then
f16_ir.py f16 (mixed build) [+ nhwc_ir.py for conv_as_linear IRs] + pack_ir.py.

- sweep_da2.py: DA-V2 depth rel-L2 / abs-rel vs the fp32 IR on held-out EVAL-X3 frames.
- plan_eval.py: DA-V2 candidates -> ViPlanner plan error on EVAL-X3 (vq-light-percep pipeline), vs the fp32 rung.
- clip_eval.py: CLIPSeg@160 p4 class agreement and plan error (REF depth + candidate segmentation).
- sweep_stu.py: DiffuseLoco students, the k3ir ddpm loop replayed on the host; 64 windows, calibration 0..31.
- sup_eval.py: DINOv2-S support net, support height / traversability error.
Results: /scratch2/dima/k1_envelope/opt/i8num/res/*.jsonl (garden).
