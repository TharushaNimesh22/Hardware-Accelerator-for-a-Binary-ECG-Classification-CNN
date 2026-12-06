#!/usr/bin/env python3
"""
Build a shared-memory image for testing the CNN accelerator (step 3), from the notebook export.

Usage (from the ecg_soc folder):
    python cnn/tools/make_shm_image.py ..\\model\\export_binary  [--count 32] [--out cnn/sim/data]

The image (shm.hex, 32768 words, $readmemh format) contains, at the addresses of shm_layout.py:
  * the CNN weight block (master copy, loaded by the accelerator once),
  * the test beats in the ECG ring buffer, packed 2 x int16 per word.  They are placed at
    global sample numbers starting at 14001, so the set CROSSES the end of the ring
    (wrap-around) and the windows alternate between even and odd start positions,
  * one beat descriptor per test beat (R-peak position + 4 RR features, results cleared).

Also written:
  cfg.hex            n_desc, wblk_base, desc_base, ring_base, ring_mask   (for the testbench)
  expected.csv       class and logits per descriptor (from the golden model)
  expected_shm.hex   the memory image AFTER the batch (results written) for a full compare
  window_check.hex   the 128-sample windows (16-bit) placed in the ring, for the testbench check
  q0_expected.hex    expected input quantisation (128 x int8 per beat)
  qrr_expected.hex   expected RR quantisation (4 x int8 per beat)
  p1/p2/p3/fc1_expected.hex   expected output of conv1/conv2/conv3 (after max-pool) and fc1,
                     int8, channel-major [channel][position], per beat
  logits_expected.hex, class_expected.hex   fc2 logits (2 x int16) and predicted class per beat
  The script checks the golden model against the notebook's test vectors before writing.
"""
import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shm_layout import *
from cnn_shm_model import SharedMemory, CnnAccelModel

BASE_N = 14001        # first window start (global sample number) -> wraps at 16384, odd start
SPACING = 129         # windows 129 samples apart -> alternating even/odd alignment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export_dir")
    ap.add_argument("--count", type=int, default=32)
    ap.add_argument("--out", default=os.path.join("cnn", "sim", "data"))
    a = ap.parse_args()

    Q = dict(np.load(os.path.join(a.export_dir, "beatcnn_int8.npz")))
    V = dict(np.load(os.path.join(a.export_dir, "test_vectors", "vectors.npz")))
    n = min(a.count, len(V["pred"]), DESC_WORDS // DESC_SIZE)

    mem = [0] * SHM_WORDS
    wb = pack_weight_block(Q)
    mem[WBLK_BASE:WBLK_BASE + len(wb)] = wb

    for k in range(n):
        s0 = BASE_N + k * SPACING
        for j, v in enumerate(V["window"][k]):
            g = s0 + j
            wa, sh = ring_word(g), 16 * ring_half(g)
            mem[wa] = (mem[wa] & ~(0xFFFF << sh) & 0xFFFFFFFF) | ((int(v) & 0xFFFF) << sh)
        d = DESC_BASE + k * DESC_SIZE
        mem[d + D_RPOS] = s0 + 48
        for i in range(4):
            mem[d + D_RR0 + i] = int(V["rr"][k][i]) & 0xFFFFFFFF

    # ---- golden model on the image, exactly as the accelerator will see it
    shm = SharedMemory(mem)
    acc = CnnAccelModel(shm)
    wtotal = acc.load_weights(WBLK_BASE)
    r_load, w_load = shm.reads, shm.writes
    res = acc.run_batch(DESC_BASE, n, RING_BASE, RING_MASK)
    r_batch, w_batch = shm.reads - r_load, shm.writes - w_load

    bad = sum((c != int(V["pred"][k])) or (lg != [int(x) for x in V["logits"][k]])
              for k, (c, lg) in enumerate(res))
    if bad:
        raise SystemExit(f"golden model disagrees with the notebook on {bad} vectors - check the export")

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "shm.hex"), "w") as f:
        f.write("".join(f"{v & 0xFFFFFFFF:08x}\n" for v in mem))
    with open(os.path.join(a.out, "expected_shm.hex"), "w") as f:
        f.write("".join(f"{v & 0xFFFFFFFF:08x}\n" for v in shm.mem))
    with open(os.path.join(a.out, "cfg.hex"), "w") as f:
        f.write("".join(f"{v:08x}\n" for v in (n, WBLK_BASE, DESC_BASE, RING_BASE, RING_MASK)))
    with open(os.path.join(a.out, "window_check.hex"), "w") as f:     # 16-bit windows, for the testbench
        f.write("".join(f"{int(v) & 0xFFFF:04x}\n" for k in range(n) for v in V["window"][k]))
    with open(os.path.join(a.out, "q0_expected.hex"), "w") as f:      # input quantisation, 128 x int8 per beat
        f.write("".join(f"{int(v) & 0xFF:02x}\n" for k in range(n) for v in V["q0"][k]))
    with open(os.path.join(a.out, "qrr_expected.hex"), "w") as f:     # RR quantisation, 4 x int8 per beat
        f.write("".join(f"{int(v) & 0xFF:02x}\n" for k in range(n) for v in V["qrr"][k]))
    for name in ("p1", "p2", "p3", "fc1"):                           # per-layer outputs, channel-major [c][t]
        with open(os.path.join(a.out, f"{name}_expected.hex"), "w") as f:
            f.write("".join(f"{int(v) & 0xFF:02x}\n" for k in range(n) for v in np.asarray(V[name][k]).reshape(-1)))
    with open(os.path.join(a.out, "logits_expected.hex"), "w") as f:  # fc2 logits, 2 x int16 per beat
        f.write("".join(f"{int(v) & 0xFFFF:04x}\n" for k in range(n) for v in V["logits"][k]))
    with open(os.path.join(a.out, "class_expected.hex"), "w") as f:   # predicted class per beat
        f.write("".join(f"{int(V['pred'][k]):02x}\n" for k in range(n)))
    with open(os.path.join(a.out, "expected.csv"), "w") as f:
        f.write("desc,r_pos,label,class,logit0,logit1\n")
        for k, (c, lg) in enumerate(res):
            f.write(f"{k},{BASE_N + k * SPACING + 48},{int(V['label'][k])},{c},{lg[0]},{lg[1]}\n")

    win_words = r_batch - 5 * n
    print(f"shared-memory image written to {a.out}/shm.hex")
    print(f"  weight block : {wtotal} words ({wtotal * 4} bytes) at word 0x{WBLK_BASE:04x}")
    print(f"  descriptors  : {n} at word 0x{DESC_BASE:04x}")
    print(f"  ring buffer  : samples {BASE_N}..{BASE_N + (n - 1) * SPACING + 127} "
          f"(wraps at {2 * RING_WORDS}), word 0x{RING_BASE:04x}, mask 0x{RING_MASK:04x}")
    print(f"golden model  : {n}/{n} beats bit-exact with the notebook test vectors")
    print("expected shared-memory transfers:")
    print(f"  LOAD_WEIGHTS : {r_load} reads, {w_load} writes (once)")
    print(f"  RUN_BATCH    : {r_batch} reads, {w_batch} writes for {n} beats")
    print(f"                 = {r_batch / n:.1f} reads + {w_batch / n:.1f} writes per beat "
          f"(5 descriptor + {win_words / n:.1f} window words read; 3 result words written)")


if __name__ == "__main__":
    main()
