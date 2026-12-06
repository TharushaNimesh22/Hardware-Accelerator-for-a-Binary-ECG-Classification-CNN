"""
Golden model of the CNN accelerator AS SEEN FROM THE SHARED MEMORY.

It touches the memory only through SharedMemory.read()/write(), in the same
order and granularity as the hardware will, so it also predicts the exact
number of shared-memory reads and writes (the "memory transfers").
The arithmetic is the bit-exact integer model of the notebook (int_forward).
"""
import numpy as np
from shm_layout import *


class SharedMemory:
    def __init__(self, words):
        self.mem = list(words) + [0] * (SHM_WORDS - len(words))
        self.reads = 0
        self.writes = 0

    def read(self, a):
        self.reads += 1
        return self.mem[a]

    def write(self, a, v):
        self.writes += 1
        self.mem[a] = v & 0xFFFFFFFF


def rq(acc, M, sh, lo, hi):
    return np.clip((acc * M + (np.int64(1) << (sh - 1))) >> sh, lo, hi)


class CnnAccelModel:
    def __init__(self, shm):
        self.shm = shm
        self.P = None                                   # local copy of the weight block

    # -------------------------------------------------------------- command 1: LOAD_WEIGHTS
    def load_weights(self, base=WBLK_BASE):
        r = self.shm.read
        hdr = [r(base + i) for i in range(WB_HDR_WORDS)]
        assert hdr[0] == WB_MAGIC, "bad weight-block magic"
        total = hdr[2]
        body = [r(base + i) for i in range(WB_HDR_WORDS, total)]   # one sequential burst
        P = {"in_M": hdr[3] & 0xFFFF, "in_sh": hdr[3] >> 16,
             "rr_mu": np.array([s32(v) for v in hdr[4:8]], np.int64),
             "rr_M": np.array([v & 0xFFFF for v in hdr[8:12]], np.int64),
             "rr_sh": np.array([v >> 16 for v in hdr[8:12]], np.int64)}
        p = 0
        for name, co, ci, k in LAYERS:
            B, M, sh = [], [], []
            for c in range(co):
                B.append(s32(body[p])); M.append(body[p + 1] & 0xFFFF); sh.append(body[p + 1] >> 16)
                p += 2
            nw = co * ci * k // 4
            by = []
            for wd in body[p:p + nw]:
                by += [s8(wd >> (8 * j)) for j in range(4)]
            p += nw
            P[name] = (np.array(by, np.int64).reshape(co, ci, k) if k > 1 else np.array(by, np.int64).reshape(co, ci),
                       np.array(B, np.int64), np.array(M, np.int64), np.array(sh, np.int64))
        assert p == total - WB_HDR_WORDS
        self.P = P
        return total

    # -------------------------------------------------------------- per-beat inference
    def _forward(self, w128, rr):
        P = self.P

        def conv(q, name, pad):
            W, B, M, sh = P[name]
            L, K = q.shape[1], W.shape[2]
            qp = np.pad(q, ((0, 0), (pad, pad)))
            acc = np.zeros((W.shape[0], L), np.int64) + B[:, None]
            for k in range(K):
                acc += W[:, :, k] @ qp[:, k:k + L]
            y = rq(acc, M[:, None], sh[:, None], 0, 127)
            return y.reshape(y.shape[0], -1, 2).max(-1)

        def fc(v, name, lo, hi):
            W, B, M, sh = P[name]
            return rq(W @ v + B, M, sh, lo, hi)

        w = np.asarray(w128, np.int64)
        xc = w - (w.sum() >> 7)
        q0 = rq(xc, P["in_M"], P["in_sh"], -128, 127)[None, :]
        qrr = rq(np.asarray(rr, np.int64) - P["rr_mu"], P["rr_M"], P["rr_sh"], -128, 127)
        p3 = conv(conv(conv(q0, "conv1", 3), "conv2", 2), "conv3", 2)
        h = fc(np.concatenate([p3.reshape(-1), qrr]), "fc1", 0, 127)
        out = fc(h, "fc2", -32768, 32767)
        return int(out.argmax()), [int(v) for v in out]

    # -------------------------------------------------------------- command 2: RUN_BATCH
    def run_batch(self, desc_base, count, ring_base=RING_BASE, ring_mask=RING_MASK):
        r, wr = self.shm.read, self.shm.write
        results = []
        for d in range(count):
            a = desc_base + d * DESC_SIZE
            n_r = r(a + D_RPOS)
            rr = [s32(r(a + D_RR0 + i)) for i in range(4)]
            s0, s1 = n_r - 48, n_r + 79                     # window = 128 samples
            win = []
            for wa in range((s0 >> 1), (s1 >> 1) + 1):      # each word read exactly once
                wd = r(ring_base + (wa & ring_mask))
                for h in (0, 1):
                    n = 2 * wa + h
                    if s0 <= n <= s1:
                        win.append(s16(wd >> (16 * h)))
            cls, lg = self._forward(win, rr)
            wr(a + D_RESULT_LOGITS, (lg[0] & 0xFFFF) | ((lg[1] & 0xFFFF) << 16))
            wr(a + D_RESULT_CYCLES, 0)                       # hardware writes its cycle count
            wr(a + D_STATUS, STATUS_DONE | cls)              # written LAST
            results.append((cls, lg))
        return results
