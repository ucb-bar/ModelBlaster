mAP50-95 (%), COCO val2017 first 500, A11/A17 pipeline, host reference (a21lib walker = k3ir s8 reference)

| rung | fp32 | bar | max (baseline) | p99.9 | p99.99 | p99.999 | selected (best mAP) | A17 |
|---|---|---|---|---|---|---|---|---|
| yolov8_nano_sc | 12.52 | 11.52 | 11.91 | 11.36 (fail) | 12.20 | 11.95 | p99.99 | PASS |
| yolov8_nano | 16.98 | 15.98 | 16.05 | 16.00 | 16.53 | 16.52 | p99.99 | PASS |
| yolov8_nano_se | 20.92 | 19.92 | 19.50 (fail) | 19.49 (fail) | 20.21 | 20.09 | p99.99 | PASS |
| yolov8_nano_sf | 24.37 | 23.37 | 22.89 (fail) | 22.49 (fail) | 23.79 | 23.62 | p99.99 | PASS |
| yolov8_nano_sh | 31.63 | 30.63 | 30.55 (fail) | 29.21 (fail) | 30.77 | 30.47 (fail) | p99.99 | PASS |
