| network | width | m4 (deployed int8) | m5 int8 default | m5 dc16 | m5 s8 | best passing (m5) | m4 -> best | vendor EP fp16 |
|---|---|---|---|---|---|---|---|---|
| mlp_control | X1 | 0.017 | 0.017 | - | - | int8 default 0.017 | 1.00x | - |
| mlp_control | X2 | 0.017 | 0.017 | - | - | int8 default 0.017 | 1.00x | - |
| mlp_control | X4 | 0.013 | 0.012 | - | - | int8 default 0.012 | 0.92x | - |
| mlp_control | X8 | 0.012 | 0.011 | - | - | int8 default 0.011 | 0.92x | - |
| mlp_control | A1 | 0.027 | 0.027 | - | - | int8 default 0.027 | 1.00x | - |
| mlp_control | A2 | 0.025 | 0.025 | - | - | int8 default 0.025 | 1.00x | - |
| mlp_control | A4 | 0.025 | 0.025 | - | - | int8 default 0.025 | 1.00x | - |
| mlp_control | A8 | 0.026 | 0.026 | - | - | int8 default 0.026 | 1.00x | - |
| mlp_control_sa | X1 | 0.005 | 0.005 | - | - | int8 default 0.005 | 1.00x | - |
| mlp_control_sa | X2 | 0.006 | 0.006 | - | - | int8 default 0.006 | 1.00x | - |
| mlp_control_sa | X4 | 0.006 | 0.006 | - | - | int8 default 0.006 | 1.00x | - |
| mlp_control_sa | X8 | 0.007 | 0.006 | - | - | int8 default 0.006 | 0.86x | - |
| mlp_control_sa | A1 | 0.013 | 0.014 | - | - | int8 default 0.014 | 1.08x | - |
| mlp_control_sa | A2 | 0.014 | 0.013 | - | - | int8 default 0.013 | 0.93x | - |
| mlp_control_sa | A4 | 0.013 | 0.013 | - | - | int8 default 0.013 | 1.00x | - |
| mlp_control_sa | A8 | 0.014 | 0.013 | - | - | int8 default 0.013 | 0.93x | - |
| mlp_control_sd | X1 | 0.018 | 0.018 | - | - | int8 default 0.018 | 1.00x | - |
| mlp_control_sd | X2 | 0.017 | 0.018 | - | - | int8 default 0.018 | 1.06x | - |
| mlp_control_sd | X4 | 0.012 | 0.013 | - | - | int8 default 0.013 | 1.08x | - |
| mlp_control_sd | X8 | 0.011 | 0.011 | - | - | int8 default 0.011 | 1.00x | - |
| mlp_control_sd | A1 | 0.027 | 0.027 | - | - | int8 default 0.027 | 1.00x | - |
| mlp_control_sd | A2 | 0.025 | 0.025 | - | - | int8 default 0.025 | 1.00x | - |
| mlp_control_sd | A4 | 0.024 | 0.025 | - | - | int8 default 0.025 | 1.04x | - |
| mlp_control_sd | A8 | 0.025 | 0.025 | - | - | int8 default 0.025 | 1.00x | - |
| mlp_control_sf | X1 | 0.044 | 0.043 | - | - | int8 default 0.043 | 0.98x | - |
| mlp_control_sf | X2 | 0.038 | 0.037 | - | - | int8 default 0.037 | 0.97x | - |
| mlp_control_sf | X4 | 0.034 | 0.033 | - | - | int8 default 0.033 | 0.97x | - |
| mlp_control_sf | X8 | 0.031 | 0.030 | - | - | int8 default 0.030 | 0.97x | - |
| mlp_control_sf | A1 | 0.077 | 0.075 | - | - | int8 default 0.075 | 0.97x | - |
| mlp_control_sf | A2 | 0.069 | 0.067 | - | - | int8 default 0.067 | 0.97x | - |
| mlp_control_sf | A4 | 0.062 | 0.062 | - | - | int8 default 0.062 | 1.00x | - |
| mlp_control_sf | A8 | 0.061 | 0.060 | - | - | int8 default 0.060 | 0.98x | - |
| dronet | X1 | 1.239 | 1.247 | - | - | int8 default 1.247 | 1.01x | 0.436 |
| dronet | X2 | 0.733 | 0.738 | - | - | int8 default 0.738 | 1.01x | 0.436 |
| dronet | X4 | 0.479 | 0.481 | - | - | int8 default 0.481 | 1.00x | 0.436 |
| dronet | X8 | 0.388 | 0.393 | - | - | int8 default 0.393 | 1.01x | 0.436 |
| dronet | A1 | 3.045 | 3.067 | 1.246 | - | dc16 1.246 | 0.41x | 0.436 |
| dronet | A2 | 1.788 | 1.795 | 0.855 | - | dc16 0.855 | 0.48x | 0.436 |
| dronet | A4 | 1.117 | 1.128 | 0.645 | - | dc16 0.645 | 0.58x | 0.436 |
| dronet | A8 | 0.777 | 0.780 | 0.516 | - | dc16 0.516 | 0.66x | 0.436 |
| dronet_sb | X1 | 0.275 | 0.275 | - | - | int8 default 0.275 | 1.00x | 0.284 |
| dronet_sb | X2 | 0.200 | 0.199 | - | - | int8 default 0.199 | 0.99x | 0.284 |
| dronet_sb | X4 | 0.167 | 0.165 | - | - | int8 default 0.165 | 0.99x | 0.284 |
| dronet_sb | X8 | 0.158 | 0.156 | - | - | int8 default 0.156 | 0.99x | 0.284 |
| dronet_sb | A1 | 0.658 | 0.648 | 0.329 | - | dc16 0.329 | 0.50x | 0.284 |
| dronet_sb | A2 | 0.425 | 0.418 | 0.324 | - | dc16 0.324 | 0.76x | 0.284 |
| dronet_sb | A4 | 0.301 | 0.294 | 0.308 | - | int8 default 0.294 | 0.98x | 0.284 |
| dronet_sb | A8 | 0.251 | 0.248 | 0.409 | - | int8 default 0.248 | 0.99x | 0.284 |
| dronet_sc | X1 | 0.420 | 0.423 | - | - | int8 default 0.423 | 1.01x | 0.282 |
| dronet_sc | X2 | 0.277 | 0.277 | - | - | int8 default 0.277 | 1.00x | 0.282 |
| dronet_sc | X4 | 0.214 | 0.213 | - | - | int8 default 0.213 | 1.00x | 0.282 |
| dronet_sc | X8 | 0.192 | 0.192 | - | - | int8 default 0.192 | 1.00x | 0.282 |
| dronet_sc | A1 | 1.052 | 1.060 | 0.504 | - | dc16 0.504 | 0.48x | 0.282 |
| dronet_sc | A2 | 0.665 | 0.669 | 0.396 | - | dc16 0.396 | 0.60x | 0.282 |
| dronet_sc | A4 | 0.457 | 0.461 | 0.335 | - | dc16 0.335 | 0.73x | 0.282 |
| dronet_sc | A8 | 0.346 | 0.342 | 0.309 | - | dc16 0.309 | 0.89x | 0.282 |
| dronet_sd | X1 | 0.656 | 0.660 | - | - | int8 default 0.660 | 1.01x | 0.35 |
| dronet_sd | X2 | 0.427 | 0.431 | - | - | int8 default 0.431 | 1.01x | 0.35 |
| dronet_sd | X4 | 0.313 | 0.314 | - | - | int8 default 0.314 | 1.00x | 0.35 |
| dronet_sd | X8 | 0.266 | 0.269 | - | - | int8 default 0.269 | 1.01x | 0.35 |
| dronet_sd | A1 | 1.639 | 1.648 | 0.701 | - | dc16 0.701 | 0.43x | 0.35 |
| dronet_sd | A2 | 1.024 | 1.031 | 0.513 | - | dc16 0.513 | 0.50x | 0.35 |
| dronet_sd | A4 | 0.700 | 0.705 | 0.437 | - | dc16 0.437 | 0.62x | 0.35 |
| dronet_sd | A8 | 0.505 | 0.524 | 0.361 | - | dc16 0.361 | 0.71x | 0.35 |
| dronet_se | X1 | 1.247 | 1.270 | - | - | int8 default 1.270 | 1.02x | 0.436 |
| dronet_se | X2 | 0.732 | 0.742 | - | - | int8 default 0.742 | 1.01x | 0.436 |
| dronet_se | X4 | 0.479 | 0.485 | - | - | int8 default 0.485 | 1.01x | 0.436 |
| dronet_se | X8 | 0.390 | 0.389 | - | - | int8 default 0.389 | 1.00x | 0.436 |
| dronet_se | A1 | 3.063 | 3.052 | 1.272 | - | dc16 1.272 | 0.42x | 0.436 |
| dronet_se | A2 | 1.784 | 1.787 | 0.871 | - | dc16 0.871 | 0.49x | 0.436 |
| dronet_se | A4 | 1.121 | 1.143 | 0.662 | - | dc16 0.662 | 0.59x | 0.436 |
| dronet_se | A8 | 0.770 | 0.798 | 0.525 | - | dc16 0.525 | 0.68x | 0.436 |
| dronet_sf | X1 | 1.573 | 1.601 | - | - | int8 default 1.601 | 1.02x | 0.445 |
| dronet_sf | X2 | 0.901 | 0.916 | - | - | int8 default 0.916 | 1.02x | 0.445 |
| dronet_sf | X4 | 0.575 | 0.600 | - | - | int8 default 0.600 | 1.04x | 0.445 |
| dronet_sf | X8 | 0.436 | 0.435 | - | - | int8 default 0.435 | 1.00x | 0.445 |
| dronet_sf | A1 | 3.950 | 3.921 | 1.603 | - | dc16 1.603 | 0.41x | 0.445 |
| dronet_sf | A2 | 2.230 | 2.261 | 1.050 | - | dc16 1.050 | 0.47x | 0.445 |
| dronet_sf | A4 | 1.386 | 1.412 | 0.777 | - | dc16 0.777 | 0.56x | 0.445 |
| dronet_sf | A8 | 0.931 | 0.996 | 0.608 | - | dc16 0.608 | 0.65x | 0.445 |
| dronet_sg | X1 | 2.102 | 2.107 | - | - | int8 default 2.107 | 1.00x | 0.537 |
| dronet_sg | X2 | 1.157 | 1.183 | - | - | int8 default 1.183 | 1.02x | 0.537 |
| dronet_sg | X4 | 0.730 | 0.831 | - | - | int8 default 0.831 | 1.14x | 0.537 |
| dronet_sg | X8 | 0.560 | 0.561 | - | - | int8 default 0.561 | 1.00x | 0.537 |
| dronet_sg | A1 | 5.082 | 5.154 | 2.082 | - | dc16 2.082 | 0.41x | 0.537 |
| dronet_sg | A2 | 2.865 | 2.850 | 1.297 | - | dc16 1.297 | 0.45x | 0.537 |
| dronet_sg | A4 | 1.740 | 1.788 | 0.912 | - | dc16 0.912 | 0.52x | 0.537 |
| dronet_sg | A8 | 1.165 | 1.162 | 0.703 | - | dc16 0.703 | 0.60x | 0.537 |
| yolov8_nano | X1 | 14.243 | 14.305 | - | 7.005 | s8 7.005 | 0.49x | 2.444 |
| yolov8_nano | X2 | 7.883 | 7.949 | - | 4.512 | s8 4.512 | 0.57x | 2.444 |
| yolov8_nano | X4 | 5.017 | 5.032 | - | 2.564 | s8 2.564 | 0.51x | 2.444 |
| yolov8_nano | X8 | 3.281 | 3.273 | - | 1.650 | s8 1.650 | 0.50x | 2.444 |
| yolov8_nano | A1 | 19.276 | 19.338 | 10.324 | 8.310 | s8 8.310 | 0.43x | 2.444 |
| yolov8_nano | A2 | 10.596 | 10.655 | 5.719 | 4.803 | s8 4.803 | 0.45x | 2.444 |
| yolov8_nano | A4 | 6.234 | 6.261 | 3.535 | 2.978 | s8 2.978 | 0.48x | 2.444 |
| yolov8_nano | A8 | 4.157 | 4.141 | 2.375 | 2.087 | s8 2.087 | 0.50x | 2.444 |
| yolov8_nano_sc | X1 | 9.334 | 9.288 | - | 4.495 | s8 4.495 | 0.48x | 2.026 |
| yolov8_nano_sc | X2 | 5.346 | 5.396 | - | 2.724 | s8 2.724 | 0.51x | 2.026 |
| yolov8_nano_sc | X4 | 3.636 | 3.642 | - | 1.716 | s8 1.716 | 0.47x | 2.026 |
| yolov8_nano_sc | X8 | 2.414 | 2.478 | - | 1.190 | s8 1.190 | 0.49x | 2.026 |
| yolov8_nano_sc | A1 | 12.570 | 12.632 | 6.738 | 5.353 | s8 5.353 | 0.43x | 2.026 |
| yolov8_nano_sc | A2 | 7.099 | 7.058 | 3.858 | 3.199 | s8 3.199 | 0.45x | 2.026 |
| yolov8_nano_sc | A4 | 4.289 | 4.292 | 2.482 | 2.194 | s8 2.194 | 0.51x | 2.026 |
| yolov8_nano_sc | A8 | 3.040 | 3.041 | 1.722 | 1.654 | s8 1.654 | 0.54x | 2.026 |
| yolov8_nano_se | X1 | 19.384 | 19.430 | - | - | int8 default 19.430 | 1.00x | 2.672 |
| yolov8_nano_se | X2 | 10.657 | 10.713 | - | - | int8 default 10.713 | 1.01x | 2.672 |
| yolov8_nano_se | X4 | 6.562 | 6.583 | - | - | int8 default 6.583 | 1.00x | 2.672 |
| yolov8_nano_se | X8 | 4.265 | 4.242 | - | - | int8 default 4.242 | 0.99x | 2.672 |
| yolov8_nano_se | A1 | 27.323 | 27.269 | 15.731 | - | dc16 15.731 | 0.58x | 2.672 |
| yolov8_nano_se | A2 | 14.761 | 14.811 | 8.625 | - | dc16 8.625 | 0.58x | 2.672 |
| yolov8_nano_se | A4 | 8.418 | 8.391 | 5.092 | - | dc16 5.092 | 0.60x | 2.672 |
| yolov8_nano_se | A8 | 5.240 | 5.237 | 3.334 | - | dc16 3.334 | 0.64x | 2.672 |
| yolov8_nano_sf | X1 | 26.397 | 26.354 | - | - | int8 default 26.354 | 1.00x | 3.057 |
| yolov8_nano_sf | X2 | 14.441 | 14.415 | - | - | int8 default 14.415 | 1.00x | 3.057 |
| yolov8_nano_sf | X4 | 8.709 | 8.686 | - | - | int8 default 8.686 | 1.00x | 3.057 |
| yolov8_nano_sf | X8 | 5.517 | 5.519 | - | - | int8 default 5.519 | 1.00x | 3.057 |
| yolov8_nano_sf | A1 | 36.563 | 36.695 | 19.699 | - | dc16 19.699 | 0.54x | 3.057 |
| yolov8_nano_sf | A2 | 19.786 | 19.916 | 10.704 | - | dc16 10.704 | 0.54x | 3.057 |
| yolov8_nano_sf | A4 | 11.211 | 11.215 | 6.319 | - | dc16 6.319 | 0.56x | 3.057 |
| yolov8_nano_sf | A8 | 6.818 | 6.840 | 4.080 | - | dc16 4.080 | 0.60x | 3.057 |
| yolov8_nano_sh | X1 | 50.333 | 50.592 | - | - | int8 default 50.592 | 1.01x | 4.78 |
| yolov8_nano_sh | X2 | 27.507 | 27.510 | - | - | int8 default 27.510 | 1.00x | 4.78 |
| yolov8_nano_sh | X4 | 16.032 | 16.096 | - | - | int8 default 16.096 | 1.00x | 4.78 |
| yolov8_nano_sh | X8 | 9.635 | 10.446 | - | - | int8 default 10.446 | 1.08x | 4.78 |
| yolov8_nano_sh | A1 | 73.355 | 73.008 | 38.668 | - | dc16 38.668 | 0.53x | 4.78 |
| yolov8_nano_sh | A2 | 38.411 | 38.650 | 20.715 | - | dc16 20.715 | 0.54x | 4.78 |
| yolov8_nano_sh | A4 | 21.036 | 21.064 | 12.076 | - | dc16 12.076 | 0.57x | 4.78 |
| yolov8_nano_sh | A8 | 12.705 | 12.476 | 7.322 | - | dc16 7.322 | 0.58x | 4.78 |
| fastdepth | X1 | 149.621 | 146.867 | - | - | int8 default 146.867 | 0.98x | - |
| fastdepth | X2 | 81.184 | 80.161 | - | - | int8 default 80.161 | 0.99x | - |
| fastdepth | X4 | 48.389 | 47.820 | - | - | int8 default 47.820 | 0.99x | - |
| fastdepth | X8 | 29.381 | 29.496 | - | - | int8 default 29.496 | 1.00x | - |
| fastdepth | A1 | 388.339 | 388.182 | - | - | int8 default 388.182 | 1.00x | - |
| fastdepth | A2 | 202.996 | 202.660 | - | - | int8 default 202.660 | 1.00x | - |
| fastdepth | A4 | 110.288 | 110.229 | - | - | int8 default 110.229 | 1.00x | - |
| fastdepth | A8 | 65.856 | 65.548 | - | - | int8 default 65.548 | 1.00x | - |
