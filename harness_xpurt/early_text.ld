/* hw-suite fs-moonshine (opt-in, XPURT_EARLY_TEXT=1): Zephyr's RISC-V reset.S leaves for the secondary harts with
 * `j arch_secondary_cpu_init` (JAL, +-1 MiB). The app library links first, so a multi-MiB generated model.c / kernels.c
 * (Moonshine's decoder, several backends) lands between .reset and smp.c and the link fails with "relocation truncated
 * to fit: R_RISCV_JAL". Placing that one function in rom_start (just before .reset) keeps the jump short; it reaches
 * everything else through `call` (auipc + jalr). Code bytes are unchanged; only the address of this function moves. */
KEEP(*(.text.arch_secondary_cpu_init))
