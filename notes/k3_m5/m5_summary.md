| network | width | m4 ms | m5 best (build) ms | m5 / m4 | vendor EP fp16 (8 A100) ms | m5 / vendor |
|---|---|---|---|---|---|---|
| mlp_control | X8 | 0.012 | 0.011 (int8 default) | 0.92 | - | - |
| mlp_control | A2 | 0.025 | 0.025 (int8 default) | 1.00 | - | - |
| mlp_control | A8 | 0.026 | 0.026 (int8 default) | 1.00 | - | - |
| mlp_control_sa | X1 | 0.005 | 0.005 (int8 default) | 1.00 | - | - |
| mlp_control_sa | X2 | 0.006 | 0.006 (int8 default) | 1.00 | - | - |
| mlp_control_sa | X4 | 0.006 | 0.006 (int8 default) | 1.00 | - | - |
| mlp_control_sa | X8 | 0.007 | 0.006 (int8 default) | 0.86 | - | - |
| mlp_control_sa | A1 | 0.013 | 0.014 (int8 default) | 1.08 | - | - |
| mlp_control_sa | A2 | 0.014 | 0.013 (int8 default) | 0.93 | - | - |
| mlp_control_sa | A4 | 0.013 | 0.013 (int8 default) | 1.00 | - | - |
| mlp_control_sa | A8 | 0.014 | 0.013 (int8 default) | 0.93 | - | - |
| mlp_control_sd | X8 | 0.011 | 0.011 (int8 default) | 1.00 | - | - |
| mlp_control_sd | A2 | 0.025 | 0.025 (int8 default) | 1.00 | - | - |
| mlp_control_sd | A8 | 0.025 | 0.025 (int8 default) | 1.00 | - | - |
| mlp_control_sf | X8 | 0.031 | 0.03 (int8 default) | 0.97 | - | - |
| mlp_control_sf | A4 | 0.062 | 0.062 (int8 default) | 1.00 | - | - |
| mlp_control_sf | A8 | 0.061 | 0.06 (int8 default) | 0.98 | - | - |
| dronet | X8 | 0.388 | 0.393 (int8 default) | 1.01 | 0.436 | 0.90 |
| dronet | A8 | 0.777 | 0.516 (dc16) | 0.66 | 0.436 | 1.18 |
| dronet_sb | X8 | 0.158 | 0.156 (int8 default) | 0.99 | 0.284 | 0.55 |
| dronet_sb | A1 | 0.658 | 0.329 (dc16) | 0.50 | 0.284 | 1.16 |
| dronet_sb | A8 | 0.251 | 0.248 (int8 default) | 0.99 | 0.284 | 0.87 |
| dronet_sc | X4 | 0.214 | 0.213 (int8 default) | 1.00 | 0.282 | 0.76 |
| dronet_sc | X8 | 0.192 | 0.192 (int8 default) | 1.00 | 0.282 | 0.68 |
| dronet_sc | A2 | 0.665 | 0.396 (dc16) | 0.60 | 0.282 | 1.40 |
| dronet_sc | A8 | 0.346 | 0.309 (dc16) | 0.89 | 0.282 | 1.10 |
| dronet_sd | X4 | 0.313 | 0.314 (int8 default) | 1.00 | 0.35 | 0.90 |
| dronet_sd | X8 | 0.266 | 0.269 (int8 default) | 1.01 | 0.35 | 0.77 |
| dronet_sd | A8 | 0.505 | 0.361 (dc16) | 0.71 | 0.35 | 1.03 |
| dronet_se | X4 | 0.479 | 0.485 (int8 default) | 1.01 | 0.436 | 1.11 |
| dronet_se | X8 | 0.39 | 0.389 (int8 default) | 1.00 | 0.436 | 0.89 |
| dronet_se | A8 | 0.77 | 0.525 (dc16) | 0.68 | 0.436 | 1.20 |
| dronet_sf | X4 | 0.575 | 0.6 (int8 default) | 1.04 | 0.445 | 1.35 |
| dronet_sf | X8 | 0.436 | 0.435 (int8 default) | 1.00 | 0.445 | 0.98 |
| dronet_sf | A8 | 0.931 | 0.608 (dc16) | 0.65 | 0.445 | 1.37 |
| dronet_sg | X4 | 0.73 | 0.831 (int8 default) | 1.14 | 0.537 | 1.55 |
| dronet_sg | X8 | 0.56 | 0.561 (int8 default) | 1.00 | 0.537 | 1.04 |
| dronet_sg | A8 | 1.165 | 0.703 (dc16) | 0.60 | 0.537 | 1.31 |
| yolov8_nano | X8 | 3.281 | 1.65 (s8) | 0.50 | 2.444 | 0.68 |
| yolov8_nano | A8 | 4.157 | 2.087 (s8) | 0.50 | 2.444 | 0.85 |
| yolov8_nano_sc | X8 | 2.414 | 1.19 (s8) | 0.49 | 2.026 | 0.59 |
| yolov8_nano_sc | A8 | 3.04 | 1.654 (s8) | 0.54 | 2.026 | 0.82 |
| yolov8_nano_se | X8 | 4.265 | 4.242 (int8 default) | 0.99 | 2.672 | 1.59 |
| yolov8_nano_se | A8 | 5.24 | 3.334 (dc16) | 0.64 | 2.672 | 1.25 |
| yolov8_nano_sf | X8 | 5.517 | 5.519 (int8 default) | 1.00 | 3.057 | 1.81 |
| yolov8_nano_sf | A8 | 6.818 | 4.08 (dc16) | 0.60 | 3.057 | 1.33 |
| yolov8_nano_sh | X8 | 9.635 | 10.446 (int8 default) | 1.08 | 4.78 | 2.19 |
| yolov8_nano_sh | A8 | 12.705 | 7.322 (dc16) | 0.58 | 4.78 | 1.53 |
| fastdepth | X8 | 29.381 | 29.496 (int8 default) | 1.00 | - | - |
| fastdepth | A8 | 65.856 | 65.548 (int8 default) | 1.00 | - | - |
