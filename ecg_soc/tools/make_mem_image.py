#!/usr/bin/env python3
"""
Build the ONE shared-memory image of the SoC (step 5): program + CNN weight block +
record header + ECG ring buffer, at the addresses of cnn/tools/shm_layout.py.

Usage (from the ecg_soc folder, after building the firmware):
    python tools/make_mem_image.py  [--fw fw/firmware.bin] [--ecg data/ecg.npy]
                                    [--model ../model/export_binary/beatcnn_int8.npz] [--out mem]

Output: mem/shm_b0.hex .. shm_b3.hex  - 4 byte lanes x 32768 lines, loaded by rtl/soc.v
        mem/shm.hex                    - same image as 32-bit words (stand-alone testbenches)
        mem/pt_expected_src0.txt       - golden R-peaks (tools/pt_golden.py), whole record
        mem/pt_expected_src1.txt       - golden R-peaks when the run starts at sample 1 (odd start)
Record header (word 0x4A00): [0] N samples, [1] first sample number (0), [2] fs (200).
ECG: sample n at word 0x6000 + ((n >> 1) & 0x1FFF), even n in bits 15:0, odd n in bits 31:16.
"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cnn", "tools"))
from shm_layout import *
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pt_golden import pan_tompkins

REC_HDR = SPARE_BASE                       # word 0x4A00 = byte 0x1_2800
FS = 200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fw", default=os.path.join("fw", "firmware.bin"))
    ap.add_argument("--ecg", default=os.path.join("data", "ecg.npy"))
    ap.add_argument("--model", default=os.path.join("..", "model", "export_binary", "beatcnn_int8.npz"))
    ap.add_argument("--out", default="mem")
    a = ap.parse_args()

    mem = [0] * SHM_WORDS
    # ---- program
    prog = open(a.fw, "rb").read()
    prog += bytes((-len(prog)) % 4)
    if len(prog) > PROG_WORDS * 4:
        raise SystemExit(f"firmware is {len(prog)} bytes - larger than the 48 KB program region")
    for i in range(len(prog) // 4):
        mem[PROG_BASE + i] = int.from_bytes(prog[4 * i:4 * i + 4], "little")
    # ---- CNN weight block (one copy: used by the accelerator AND the software CNN)
    wb = pack_weight_block(dict(np.load(a.model)))
    mem[WBLK_BASE:WBLK_BASE + len(wb)] = wb
    # ---- ECG record, packed 2 x int16 per word in the ring buffer
    x = np.load(a.ecg).astype(np.int64)
    n = len(x)
    if n > 2 * RING_WORDS:
        raise SystemExit(f"record has {n} samples - the ring buffer holds {2 * RING_WORDS}")
    for i, v in enumerate(x):
        wa, sh = ring_word(i), 16 * ring_half(i)
        mem[wa] = (mem[wa] & ~(0xFFFF << sh) & 0xFFFFFFFF) | ((int(v) & 0xFFFF) << sh)
    mem[REC_HDR + 0], mem[REC_HDR + 1], mem[REC_HDR + 2] = n, 0, FS

    os.makedirs(a.out, exist_ok=True)
    for lane in range(4):
        with open(os.path.join(a.out, f"shm_b{lane}.hex"), "w") as f:
            f.write("".join(f"{(w >> (8 * lane)) & 0xFF:02x}\n" for w in mem))
    with open(os.path.join(a.out, "shm.hex"), "w") as f:
        f.write("".join(f"{w:08x}\n" for w in mem))
    xs = [int(v) for v in x]
    for src in (0, 1):
        pk = [p + src for p in pan_tompkins(xs[src:])]
        with open(os.path.join(a.out, f"pt_expected_src{src}.txt"), "w") as f:
            f.write(f"{len(pk)}\n" + "".join(f"{p}\n" for p in pk))
    print(f"shared-memory image -> {a.out}/shm_b0..b3.hex (+ shm.hex, pt_expected_src0/1.txt)")
    print(f"  program      : {len(prog):6d} bytes at 0x0_0000 (region 48 KB, {100 * len(prog) / (PROG_WORDS * 4):.0f} % used)")
    print(f"  weight block : {4 * len(wb):6d} bytes at 0x0_C000")
    print(f"  record header: N = {n} samples ({n / FS:.1f} s) at 0x1_2800")
    print(f"  ECG ring     : {n} samples packed in {(n + 1) // 2} words at 0x1_8000")


if __name__ == "__main__":
    main()
