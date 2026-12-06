"""
Shared-memory layout of the ECG SoC (single 128 KB dual-port memory) and the
CNN accelerator data formats.  ONE source of truth for: the image builder, the
golden model, the testbenches and (later) the firmware header.

All addresses here are 32-bit WORD addresses (byte address >> 2).
"""
import numpy as np

SHM_WORDS = 32768                      # 128 KB

# ------------------------------------------------------------------ memory map (word addresses)
PROG_BASE,  PROG_WORDS  = 0x0000, 0x3000   # 0x0_0000-0x0_BFFF  48 KB  program, data, stack
WBLK_BASE,  WBLK_WORDS  = 0x3000, 0x1600   # 0x0_C000-0x1_17FF  22 KB  CNN weight block
DESC_BASE,  DESC_WORDS  = 0x4600, 0x0200   # 0x1_1800-0x1_1FFF   2 KB  beat descriptors (64 x 8 words)
PEAK_BASE,  PEAK_WORDS  = 0x4800, 0x0200   # 0x1_2000-0x1_27FF   2 KB  R-peak list
SPARE_BASE, SPARE_WORDS = 0x4A00, 0x1600   # 0x1_2800-0x1_7FFF  22 KB  spare
RING_BASE,  RING_WORDS  = 0x6000, 0x2000   # 0x1_8000-0x1_FFFF  32 KB  ECG ring buffer
RING_MASK = RING_WORDS - 1                 # 0x1FFF -> 8192 words = 16384 samples (82 s @ 200 Hz)

# ------------------------------------------------------------------ ECG ring buffer
# Global sample number n (never resets).  Two int16 samples per word:
#   word = RING_BASE + ((n >> 1) & RING_MASK),  even n = bits [15:0], odd n = bits [31:16]
def ring_word(n):
    return RING_BASE + ((n >> 1) & RING_MASK)

def ring_half(n):
    return n & 1

# ------------------------------------------------------------------ beat descriptor (8 words)
DESC_SIZE = 8
D_RPOS, D_RR0, D_RESULT_LOGITS, D_RESULT_CYCLES, D_STATUS = 0, 1, 5, 6, 7
#   word 0      : R-peak global sample number n_R          (CPU writes)   window = n_R-48 .. n_R+79
#   word 1..4   : RR features rr0..rr3 (int32)             (CPU writes)
#   word 5      : logit0 [15:0] | logit1 [31:16] (int16)   (accelerator writes)
#   word 6      : accelerator cycles for this beat          (accelerator writes)
#   word 7      : status: bit31 = DONE, bit0 = class (1 = ABN)  (accelerator writes LAST)
STATUS_DONE = 1 << 31

# ------------------------------------------------------------------ weight block
WB_MAGIC = 0x314E4E43                  # "CNN1"
WB_VERSION = 1
LAYERS = [  # name, out, in, k   (fc layers: k = 1)
    ("conv1", 8, 1, 7), ("conv2", 16, 8, 5), ("conv3", 32, 16, 5),
    ("fc1", 32, 516, 1), ("fc2", 2, 32, 1)]
WB_HDR_WORDS = 16
#   header word 0 magic, 1 version, 2 total words, 3 in_M | in_sh<<16,
#               4..7 rr_mu[0..3], 8..11 rr_M[i] | rr_sh[i]<<16, 12..15 reserved
#   then for each layer in LAYERS order:
#       params : per output channel c: [B[c] (int32)], [M[c] | sh[c]<<16]   (2 words / channel)
#       weights: int8, flattened [out][in][k], 4 per word, little-endian (byte 0 = bits 7:0)


def pack_weight_block(Q):
    """Q = dict from beatcnn_int8.npz  ->  list of 32-bit words"""
    w = [WB_MAGIC, WB_VERSION, 0, (int(Q["in_M"]) & 0xFFFF) | (int(Q["in_sh"]) << 16)]
    w += [int(v) & 0xFFFFFFFF for v in Q["rr_mu"]]
    w += [(int(m) & 0xFFFF) | (int(s) << 16) for m, s in zip(Q["rr_M"], Q["rr_sh"])]
    w += [0] * 4
    for name, co, ci, k in LAYERS:
        B, M, sh = Q[f"{name}_B"], Q[f"{name}_M"], Q[f"{name}_sh"]
        assert len(B) == co
        for c in range(co):
            w += [int(B[c]) & 0xFFFFFFFF, (int(M[c]) & 0xFFFF) | (int(sh[c]) << 16)]
        Wb = (np.asarray(Q[f"{name}_W"]).reshape(-1).astype(np.int64) & 0xFF)
        assert Wb.size == co * ci * k and Wb.size % 4 == 0
        for i in range(0, Wb.size, 4):
            w.append(int(Wb[i] | (Wb[i + 1] << 8) | (Wb[i + 2] << 16) | (Wb[i + 3] << 24)))
    w[2] = len(w)
    assert len(w) <= WBLK_WORDS, "weight block does not fit its region"
    return w


def s32(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v & 0x80000000 else v


def s16(v):
    v &= 0xFFFF
    return v - (1 << 16) if v & 0x8000 else v


def s8(v):
    v &= 0xFF
    return v - 256 if v & 0x80 else v
