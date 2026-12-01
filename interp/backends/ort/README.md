# ONNX Runtime unit (VENTUNO A10 vendor-runtime arm)

`xk_ort.c` / `xk_ort.h`: `model NAME ort ONNX INPUT.raw`, one ONNX Runtime CPU inference per job (`-DXK_ORT`, built
into the `ventuno` target when the ORT headers are present).
