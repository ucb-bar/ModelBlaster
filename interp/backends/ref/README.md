# Reference back end (portable C)

The numerics model of every optimised back end and the host build's only kernels: `kern_ref.c` (reference kernels,
`mbpi_ref_run`), `kern_s8_ref.c` (static int8 reference), `kern_stub.c` (the optimised-kernel entry points mapped to the
reference on hosts without a target back end).
