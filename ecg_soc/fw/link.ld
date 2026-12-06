/* Program region of the shared memory: 0x0000_0000 - 0x0000_BFFF (48 KB), stack at the top */
MEMORY { RAM (rwx) : ORIGIN = 0x00000000, LENGTH = 48K }
SECTIONS {
    .text : { *(.text.start) *(.text*) } > RAM
    .rodata : { *(.rodata*) *(.srodata*) } > RAM
    .data : { *(.data*) *(.sdata*) } > RAM
    .bss (NOLOAD) : { . = ALIGN(4); __bss_start = .; *(.bss*) *(.sbss*) *(COMMON) . = ALIGN(4); __bss_end = .; } > RAM
}
ASSERT(__bss_end <= 0xC000 - 0x800, "program + data + 2 KB stack do not fit in the 48 KB program region")
