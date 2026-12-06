#!/usr/bin/env python3
"""
Step 4.1: reference layout of the local weight memory for P MAC lanes.

Usage (from the ecg_soc folder):
    python cnn/tools/make_wlane_vectors.py ..\\model\\export_binary  [--out cnn/sim/data]

Writes, for P = 1, 2, 4, 8, 16:
    wblk.hex               the weight block exactly as in shared memory (5154 words)
    wlane_P<P>.hex         expected lane contents: LANE_DEPTH lines, each line = P bytes
                           (lane P-1 ... lane 0, lane 0 in the lowest byte), unused = 00
    wparam.hex             expected param RAM (180 words, same for every P)
    wlane_info.txt         lane depth and layer bases per P (also printed)
The layout rule (same as cnn/rtl/cnn_layout.vh):
    lane = co mod P,  lane address = LB_L + (co div P) * CK_L + (ci*k + kk)
"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shm_layout import LAYERS, pack_weight_block

PS = (1, 2, 4, 8, 16)


def lane_layout(Q, P):
    """-> (lanes[P][depth] int bytes, bases, depth)"""
    bases, b = [], 0
    for name, co, ci, k in LAYERS:
        bases.append(b)
        b += ((co + P - 1) // P) * ci * k
    depth = b
    lanes = np.zeros((P, depth), dtype=np.int64)
    for (name, co, ci, k), lb in zip(LAYERS, bases):
        W = np.asarray(Q[f"{name}_W"]).reshape(co, ci * k).astype(np.int64) & 0xFF
        ck = ci * k
        for c in range(co):
            lanes[c % P, lb + (c // P) * ck: lb + (c // P) * ck + ck] = W[c]
    return lanes, bases, depth


def params(Q):
    w = []
    for name, co, ci, k in LAYERS:
        for c in range(co):
            w += [int(Q[f"{name}_B"][c]) & 0xFFFFFFFF,
                  (int(Q[f"{name}_M"][c]) & 0xFFFF) | (int(Q[f"{name}_sh"][c]) << 16)]
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export", help="folder with beatcnn_int8.npz")
    ap.add_argument("--out", default="cnn/sim/data")
    a = ap.parse_args()
    Q = np.load(os.path.join(a.export, "beatcnn_int8.npz"))
    os.makedirs(a.out, exist_ok=True)

    wb = pack_weight_block(Q)
    with open(os.path.join(a.out, "wblk.hex"), "w") as f:
        f.write("".join(f"{v & 0xFFFFFFFF:08x}\n" for v in wb))
    pw = params(Q)
    with open(os.path.join(a.out, "wparam.hex"), "w") as f:
        f.write("".join(f"{v:08x}\n" for v in pw))

    info = []
    for P in PS:
        lanes, bases, depth = lane_layout(Q, P)
        with open(os.path.join(a.out, f"wlane_P{P}.hex"), "w") as f:
            for adr in range(depth):
                f.write("".join(f"{lanes[j, adr]:02x}" for j in reversed(range(P))) + "\n")
        used = sum(co * ci * k for _, co, ci, k in LAYERS)
        line = (f"P={P:2d}: lane depth {depth:5d} x {P:2d} lanes = {depth * P:6d} bytes "
                f"({used} used, {100 * used / (depth * P):5.1f} %)  layer bases {bases}")
        info.append(line); print(line)
    with open(os.path.join(a.out, "wlane_info.txt"), "w") as f:
        f.write("\n".join(info) + "\n")
    print(f"weight block {len(wb)} words, params {len(pw)} words -> {a.out}")


if __name__ == "__main__":
    main()
