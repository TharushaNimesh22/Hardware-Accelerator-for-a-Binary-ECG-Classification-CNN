#!/usr/bin/env python3
"""
Step 2.5 checker: verifies the beats classified by the RISC-V (UART log) against the
bit-exact Python integer model, using the same ECG data and the exported int8 weights.

Usage (from the ecg_soc folder):
    python tools/verify_cnn_beats.py --log sim/run_2_5.log --model ../model/export_binary/beatcnn_int8.npz

    --log    simulation transcript (ModelSim "# " prefixes are handled) or board UART log
    --ecg    ECG RAM image used in the run (default data/ecg.hex)
    --model  beatcnn_int8.npz from the notebook export
    --ann    optional MIT-BIH annotations written by ecg_to_hex.py (default data/annotations.csv)

Checks per classified beat:
    1. the 4 RR features computed by the firmware == notebook's rr_features_int()
    2. logits and class from the RISC-V        == Python integer model (int_forward)
and, if annotations exist, shows the true AAMI label of each beat.
"""
import argparse
import os
import numpy as np

PRE, POST, WIN = 48, 80, 128
RR_HIST, RR_LONG = 8, 32


# ------------------------------------------------------------------ log parsing
def read_log(path):
    sections, cur = {}, None
    for raw in open(path, encoding="utf-8", errors="replace"):
        line = raw.rstrip("\r\n")
        if line.startswith("# "):
            line = line[2:]
        elif line == "#":
            continue
        line = line.strip()
        if line.startswith("#") and line[1:].replace("_", "").isalpha():
            cur = line[1:]
            sections.setdefault(cur, [])
            continue
        if cur and line and line[0].isdigit():
            sections[cur].append(line.split(","))
    return sections


def read_ecg_hex(path):
    words = [int(l, 16) for l in open(path) if l.strip()]
    words = [w - (1 << 32) if w >= 1 << 31 else w for w in words]
    n = words[0]
    return np.array(words[1:1 + n], dtype=np.int64)


# ------------------------------------------------------------------ notebook-equivalent code
def rr_features_int(r):
    n = len(r)
    feats = np.zeros((n, 4), dtype=np.int64)
    hist = []
    for i in range(1, n - 1):
        pre, post = int(r[i] - r[i - 1]), int(r[i + 1] - r[i])
        h, hl = hist[-RR_HIST:] or [pre], hist[-RR_LONG:] or [pre]
        a8, a32 = sum(h) // len(h), sum(hl) // len(hl)
        feats[i] = ((pre * 256) // max(a8, 1), (post * 256) // max(a8, 1),
                    (pre * 256) // max(post, 1), (pre * 256) // max(a32, 1))
        hist.append(pre)
    return feats


def rq(acc, M, sh, lo, hi):
    return np.clip((acc * M + (np.int64(1) << (sh - 1))) >> sh, lo, hi)


def int_forward(Q, w128, rr):
    def conv(q, name, pad):
        W, B = Q[f"{name}_W"].astype(np.int64), Q[f"{name}_B"].astype(np.int64)
        M, sh = Q[f"{name}_M"].astype(np.int64), Q[f"{name}_sh"].astype(np.int64)
        L, K = q.shape[1], W.shape[2]
        qp = np.pad(q, ((0, 0), (pad, pad)))
        acc = np.zeros((W.shape[0], L), np.int64) + B[:, None]
        for k in range(K):
            acc += W[:, :, k] @ qp[:, k:k + L]
        y = rq(acc, M[:, None], sh[:, None], 0, 127)
        return y.reshape(y.shape[0], -1, 2).max(-1)

    def fc(v, name, lo, hi):
        W, B = Q[f"{name}_W"].astype(np.int64), Q[f"{name}_B"].astype(np.int64)
        return rq(W @ v + B, Q[f"{name}_M"].astype(np.int64), Q[f"{name}_sh"].astype(np.int64), lo, hi)

    w = w128.astype(np.int64)
    xc = w - (w.sum() >> 7)
    q0 = rq(xc, int(Q["in_M"]), int(Q["in_sh"]), -128, 127)[None, :]
    qrr = rq(rr.astype(np.int64) - Q["rr_mu"].astype(np.int64), Q["rr_M"].astype(np.int64),
             Q["rr_sh"].astype(np.int64), -128, 127)
    p3 = conv(conv(conv(q0, "conv1", 3), "conv2", 2), "conv3", 2)
    cat = np.concatenate([p3.reshape(-1), qrr])
    h = fc(cat, "fc1", 0, 127)
    out = fc(h, "fc2", -32768, 32767)
    return int(out.argmax()), out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--ecg", default="data/ecg.hex")
    ap.add_argument("--model", required=True)
    ap.add_argument("--ann", default="data/annotations.csv")
    a = ap.parse_args()

    sec = read_log(a.log)
    if "CNN_BEATS" not in sec or "BEATS" not in sec:
        raise SystemExit("log has no #BEATS / #CNN_BEATS section - did the run reach #END?")
    peaks = np.array([int(r[1]) for r in sec["BEATS"]])
    feats = rr_features_int(peaks)
    x = read_ecg_hex(a.ecg)
    Q = dict(np.load(a.model))

    ann = None
    if a.ann and os.path.exists(a.ann):
        rows = [l.strip().split(",") for l in open(a.ann)][1:]
        ann = (np.array([int(r[0]) for r in rows]), [r[2] for r in rows])

    print(f"{'beat':>4} {'sample':>6} {'true':>4} {'RISC-V':>6} {'Python':>6} "
          f"{'logits RISC-V':>15} {'logits Python':>15}  RR  result")
    n_ok = 0
    rows = sec["CNN_BEATS"]
    for r in rows:
        i, smp = int(r[0]), int(r[1])
        f_fw = np.array([int(v) for v in r[7:11]])
        cls_fw = 1 if r[11] == "ABN" else 0
        lg_fw = [int(v) for v in r[12:12 + 2]]
        rr_ok = bool((f_fw == feats[i]).all())
        cls_py, lg_py = int_forward(Q, x[smp - PRE: smp + POST], feats[i])
        ok = rr_ok and cls_py == cls_fw and list(lg_py) == lg_fw
        n_ok += ok
        true = "-"
        if ann is not None and len(ann[0]):
            j = int(np.argmin(np.abs(ann[0] - smp)))
            if abs(ann[0][j] - smp) <= 10:
                true = ann[1][j]
        name = ["N", "ABN"]
        print(f"{i:>4} {smp:>6} {true:>4} {name[cls_fw]:>6} {name[cls_py]:>6} "
              f"{str(lg_fw):>15} {str(list(map(int, lg_py))):>15}  {'ok' if rr_ok else 'DIFF'}  "
              f"{'PASS' if ok else 'FAIL'}")
    print(f"\n{n_ok}/{len(rows)} beats bit-exact (RR features, logits, class) -> "
          f"{'PASS' if n_ok == len(rows) else 'FAIL'}")
    if ann is not None:
        print("true = AAMI label of the nearest annotated beat (within 50 ms); "
              "the model predicts N vs ABN (S, V, F = ABN)")


if __name__ == "__main__":
    main()
