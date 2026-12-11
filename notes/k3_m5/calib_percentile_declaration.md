# Static int8 YOLO rungs: percentile activation calibration — candidate set (declared before scoring)

Declared 2026-12-01 by the k3-kern-m5 agent on Dima's answer to Q486, before any candidate IR is extracted or scored.

**Candidates.** All five YOLOv8 rungs (yolov8_nano at 160, _sc 128, _se 192, _sf 224, _sh 320) get four static int8 builds.
They differ only in how the per-tensor activation clip is set:

| name | per-tensor activation range | how it is set |
|---|---|---|
| max (baseline) | max |t| | the current A21 build: build/k1/<net>/int8 |
| p99.9 | 99.9th percentile of \|t\| | MB_INT8_CALIB_POLICY=p99.9 |
| p99.99 | 99.99th percentile of \|t\| | MB_INT8_CALIB_POLICY=p99.99 |
| p99.999 | 99.999th percentile of \|t\| | MB_INT8_CALIB_POLICY=p99.999 |

Each percentile is taken over |t| pooled across all calibration samples, as extract_graph does.

**Held fixed** across all four candidates:
- the extractor: ModelBlaster a21-islands-k1, the A21 worktree mb_k1;
- the calibration set: 32 samples, the same A8/A11 banks (a8_recal/inputs/coco_<S>.npz, calib[0:32], golden anchor calib[0]);
- per-channel weights (--per-channel), as now;
- the extraction script, a21_extract.py.

**Scoring.** Every candidate on every rung is scored on the host reference: COCO val2017, first 500 images, the A11 /
A17 pipeline, mAP50-95. The bar is fp32 mAP minus 1.0.

**Selection.** Per rung, the candidate with the best mAP is selected. No other setting is tried, whatever the result.
- If the selected candidate passes A17, it gets an s8 plan, a board gate (--check 0 and golden match) and profiles.
- A rung whose best candidate fails keeps its current build.

This changes the A8 calibration rule (max -> percentile) for the selected rungs: a [?] tradeoff for Dima's review before
any presented use.
