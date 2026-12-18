| network | width / cluster | before (649e14dc rvv_x60) | after, default rvv_x60 | after, IME (ime_x60, opt-in) | vendor (EP, 4 workers harts 0-3) |
|---|---|---|---|---|---|
| yolov8_nano | w1 c0 | 91.32 | 63.58 | 16.24 | EP int8 10.32 (passes A17) |
| yolov8_nano | w2 c0 | - | - | 13.85 |  |
| yolov8_nano | w4 c0 | 45.62 | 26.85 | 12.93 |  |
| yolov8_nano | w1 c1 | 99.05 | 65.21 | - (no IME) |  |
| | max_abs_err all runs | 0 | | | |
| yolov8_nano_sc | w1 c0 | 57.35 | 41.17 | 10.47 | EP int8 7.93 (passes) |
| yolov8_nano_sc | w2 c0 | - | - | 10.19 |  |
| yolov8_nano_sc | w4 c0 | 32.75 | 19.86 | 10.34 |  |
| yolov8_nano_sc | w1 c1 | 63.32 | 42.37 | - (no IME) |  |
| | max_abs_err all runs | 0 | | | |
| yolov8_nano_se | w1 c0 | 109.44 | 105.96 | 31.95 | EP fp16 38.16 (int8 12.33 fails A17) |
| yolov8_nano_se | w2 c0 | - | - | 25.04 |  |
| yolov8_nano_se | w4 c0 | 52.57 | 48.03 | 20.87 |  |
| yolov8_nano_se | w1 c1 | 120.72 | 117.06 | - (no IME) |  |
| | max_abs_err all runs | 0 | | | |
| yolov8_nano_sf | w1 c0 | 169.46 | 165.16 | 104.22 | EP fp16 51.09 (int8 15.32 fails) |
| yolov8_nano_sf | w2 c0 | - | - | 72.67 |  |
| yolov8_nano_sf | w4 c0 | 79.41 | 76.14 | 50.44 |  |
| yolov8_nano_sf | w1 c1 | 189.46 | 184.46 | - (no IME) |  |
| | max_abs_err all runs | 0 | | | |
| yolov8_nano_sh | w1 c0 | 312.53 | 304.89 | 180.03 | EP fp16 94.56 (int8 27.34, A17 n/a) |
| yolov8_nano_sh | w2 c0 | - | - | 131.11 |  |
| yolov8_nano_sh | w4 c0 | 154.07 | 145.89 | 93.08 |  |
| yolov8_nano_sh | w1 c1 | 356.54 | 338.84 | - (no IME) |  |
| | max_abs_err all runs | 0 | | | |
| dronet | w1 c0 | 4.26 | 4.22 | 1.72 | EP fp16 2.44 (int8 1.49 fails A17) |
| dronet | w2 c0 | - | - | 1.77 |  |
| dronet | w4 c0 | 2.69 | 2.61 | 1.72 |  |
| dronet | w1 c1 | 4.72 | 4.64 | - (no IME) |  |
| | max_abs_err all runs | 0 | | | |
