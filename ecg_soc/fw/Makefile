# Build firmware for PicoRV32 (RV32IM).
#   GNU toolchain (default):   make            (needs riscv64-unknown-elf-gcc or riscv32-...)
#   Zig as a cross compiler:   make ZIG=1      (pip install ziglang)
CROSS   ?= riscv64-unknown-elf-
CFLAGS  = -O2 -ffreestanding -fno-builtin -nostdlib -Wall
# board build: make SWCHECK=-1  (software CNN check on every beat); simulation default: 1
ifdef SWCHECK
CFLAGS += -DCNN_SW_CHECK=$(SWCHECK)
endif
ifeq ($(ZIG),1)
CC      = python3 -m ziglang cc -target riscv32-freestanding-none -mcpu=generic_rv32+m+zicsr -mno-relax
OBJCOPY = python3 -m ziglang objcopy
else
CC      = $(CROSS)gcc -march=rv32im_zicsr -mabi=ilp32
OBJCOPY = $(CROSS)objcopy
endif

# Step 5: the firmware is now one part of the shared-memory image.
# After 'make', build the image from the ecg_soc folder:  python tools/make_mem_image.py
all: firmware.bin

firmware.elf: start.S main.c beatcnn_shm.c test_vectors.h link.ld
	$(CC) $(CFLAGS) -T link.ld -o $@ start.S main.c beatcnn_shm.c -lgcc

firmware.bin: firmware.elf
	$(OBJCOPY) -O binary $< $@

clean:
	rm -f firmware.elf firmware.bin firmware_b*.hex
