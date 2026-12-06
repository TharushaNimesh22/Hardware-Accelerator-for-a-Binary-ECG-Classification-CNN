#!/usr/bin/env python3
"""
Step 3.1: test cases for the MAC and requantisation units, taken from the REAL model.

Usage (from the ecg_soc folder):
    python cnn/tools/make_unit_vectors.py ..\\model\\export_binary

Each case = one output value of the network, computed the way the accelerator will:
    acc = bias + sum(w_i * x_i)   (MAC unit)   ->   y = requant(acc, M, sh, mode)
Cases: input quantisation (q0), RR quantisation, conv1 (pre-pool), fc1 and fc2 (logits).
Output: cnn/sim/data/unit_vectors.hex, one record per case (32-bit words):
    word 0 : n_pairs[15:0] | mode[17:16] | sh[29:24]      (0xFFFFFFFF = end)
    word 1 : bias (int32)      word 2 : M      word 3 : expected y (int32)
    then n_pairs words: weight[7:0] | activation[15:8]
"""
import argparse, os
import numpy as np


def rq(acc, M, sh, lo, hi):
    return int(np.clip((int(acc) * int(M) + (1 << (int(sh) - 1))) >> int(sh), lo, hi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export_dir")
    ap.add_argument("--out", default=os.path.join("cnn", "sim", "data"))
    a = ap.parse_args()
    Q = dict(np.load(os.path.join(a.export_dir, "beatcnn_int8.npz")))
    V = dict(np.load(os.path.join(a.export_dir, "test_vectors", "vectors.npz")))

    recs, stats = [], {}
    max_acc, sh_all = 0, []

    def add(kind, pairs, bias, M, sh, mode, expect):
        nonlocal max_acc
        lo, hi = {0: (0, 127), 1: (-128, 127), 2: (-32768, 32767)}[mode]
        acc = int(bias) + sum(int(w) * int(x) for w, x in pairs)
        max_acc = max(max_acc, abs(acc))
        y = rq(acc, M, sh, lo, hi)
        assert y == int(expect), f"{kind}: reference mismatch"
        sh_all.append(int(sh))
        recs.append((len(pairs) | (mode << 16) | (int(sh) << 24), int(bias), int(M), y, pairs))
        stats[kind] = stats.get(kind, 0) + 1

    for v in range(4):                                     # input quantisation
        w = V["window"][v].astype(np.int64)
        xc = w - (w.sum() >> 7)
        for i in range(128):
            add("input_quant", [], xc[i], Q["in_M"], Q["in_sh"], 1, V["q0"][v][i])
    for v in range(32):                                    # RR quantisation
        for i in range(4):
            add("rr_quant", [], int(V["rr"][v][i]) - int(Q["rr_mu"][i]), Q["rr_M"][i], Q["rr_sh"][i], 1,
                V["qrr"][v][i])
    W1 = Q["conv1_W"]
    for v in range(4):                                     # conv1 (before max-pool)
        xp = np.pad(V["q0"][v].astype(np.int64), (3, 3))
        for c in range(8):
            for l in range(128):
                pairs = [(int(W1[c, 0, k]), int(xp[l + k])) for k in range(7)]
                acc = int(Q["conv1_B"][c]) + sum(p * q for p, q in pairs)
                exp = rq(acc, Q["conv1_M"][c], Q["conv1_sh"][c], 0, 127)
                add("conv1", pairs, Q["conv1_B"][c], Q["conv1_M"][c], Q["conv1_sh"][c], 0, exp)
    for v in range(2):                                     # fc1 (516 inputs)
        for o in range(32):
            pairs = list(zip(Q["fc1_W"][o].tolist(), V["cat"][v].tolist()))
            add("fc1", pairs, Q["fc1_B"][o], Q["fc1_M"][o], Q["fc1_sh"][o], 0, V["fc1"][v][o])
    for v in range(32):                                    # fc2 (logits)
        for o in range(2):
            pairs = list(zip(Q["fc2_W"][o].tolist(), V["fc1"][v].tolist()))
            add("fc2", pairs, Q["fc2_B"][o], Q["fc2_M"][o], Q["fc2_sh"][o], 2, V["logits"][v][o])

    assert max_acc < 2 ** 31, "accumulator exceeds int32"
    assert 1 <= min(sh_all) and max(sh_all) <= 47, "shift out of the supported range 1..47"
    os.makedirs(a.out, exist_ok=True)
    m32 = 0xFFFFFFFF
    with open(os.path.join(a.out, "unit_vectors.hex"), "w") as f:
        for hdr, b, M, y, pairs in recs:
            f.write(f"{hdr & m32:08x}\n{b & m32:08x}\n{M & m32:08x}\n{y & m32:08x}\n")
            for w, x in pairs:
                f.write(f"{(w & 0xFF) | ((x & 0xFF) << 8):08x}\n")
        f.write("ffffffff\n")
    print(f"{len(recs)} cases written to {a.out}/unit_vectors.hex: {stats}")
    print(f"largest |accumulator| = {max_acc} (< 2^{max_acc.bit_length()}), shifts {min(sh_all)}..{max(sh_all)}")


if __name__ == "__main__":
    main()
