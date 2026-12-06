// Software CNN (reference) that reads its weights from the SHARED-MEMORY WEIGHT BLOCK -
// the same single copy the CNN accelerator loads (format: cnn/docs/interface_spec.md §4).
// Bit-exact with the Python integer model, beatcnn_ref.c and the accelerator.
// Link with -lgcc (64-bit shifts).  Replaces beatcnn_ref.c + beatcnn_params.h in the firmware.
#include <stdint.h>

#ifndef BC_WBLK_ADDR
#define BC_WBLK_ADDR 0x0000C000u            // shared memory: weight block (word 0x3000)
#endif
const uint32_t *bc_wblk = (const uint32_t *)BC_WBLK_ADDR;

#define WB_MAGIC 0x314E4E43u
// word offsets inside the block (fixed by the network shape, see shm_layout.py)
#define P_CONV1 16
#define W_CONV1 32
#define P_CONV2 46
#define W_CONV2 78
#define P_CONV3 238
#define W_CONV3 302
#define P_FC1   942
#define W_FC1   1006
#define P_FC2   5134
#define W_FC2   5138

static inline int32_t rq(int64_t acc, int32_t M, int sh, int32_t lo, int32_t hi) {
    int64_t y = (acc * M + ((int64_t)1 << (sh - 1))) >> sh;      // arithmetic shift
    return y < lo ? lo : (y > hi ? hi : (int32_t)y);
}
#define PB(p, c)  ((int32_t)bc_wblk[(p) + 2 * (c)])               // bias
#define PM(p, c)  ((int32_t)(bc_wblk[(p) + 2 * (c) + 1] & 0xFFFF)) // multiplier
#define PS(p, c)  ((int)(bc_wblk[(p) + 2 * (c) + 1] >> 16))        // shift

static void conv_relu_pool(const int8_t *in, int cin, int len, int pofs, int wofs, int cout, int K, int8_t *out) {
    const int8_t *W = (const int8_t *)(bc_wblk + wofs);          // int8 [co][ci][k], little-endian
    int pad = K / 2;
    for (int co = 0; co < cout; co++) {
        int32_t B = PB(pofs, co), M = PM(pofs, co); int sh = PS(pofs, co);
        for (int l = 0; l < len; l += 2) {
            int32_t best = 0;
            for (int j = 0; j < 2; j++) {
                int64_t acc = B;
                for (int ci = 0; ci < cin; ci++)
                    for (int k = 0; k < K; k++) {
                        int p = l + j + k - pad;
                        if (p >= 0 && p < len) acc += W[(co * cin + ci) * K + k] * in[ci * len + p];
                    }
                int32_t v = rq(acc, M, sh, 0, 127);
                if (v > best) best = v;
            }
            out[co * (len / 2) + l / 2] = (int8_t)best;
        }
    }
}

// window: 128 raw ADC samples (R at index 48); rr: pre*256/avg8, post*256/avg8, pre*256/post, pre*256/avg32
// logits (optional): 2 values.  Returns the class (0 = N, 1 = ABN), or -1 if the weight block is missing.
int beatcnn_classify(const int16_t *window, const int32_t *rr, int32_t *logits) {
    static int8_t q0[128], p1[8 * 64], p2[16 * 32], cat[32 * 16 + 4], h[32];
    if (bc_wblk[0] != WB_MAGIC) return -1;
    int32_t in_M = bc_wblk[3] & 0xFFFF; int in_sh = bc_wblk[3] >> 16;
    int32_t sum = 0;
    for (int i = 0; i < 128; i++) sum += window[i];
    int32_t mean = sum >> 7;
    for (int i = 0; i < 128; i++) q0[i] = (int8_t)rq(window[i] - mean, in_M, in_sh, -128, 127);
    conv_relu_pool(q0, 1, 128, P_CONV1, W_CONV1, 8, 7, p1);
    conv_relu_pool(p1, 8, 64, P_CONV2, W_CONV2, 16, 5, p2);
    conv_relu_pool(p2, 16, 32, P_CONV3, W_CONV3, 32, 5, cat);
    for (int i = 0; i < 4; i++)
        cat[512 + i] = (int8_t)rq(rr[i] - (int32_t)bc_wblk[4 + i], bc_wblk[8 + i] & 0xFFFF, bc_wblk[8 + i] >> 16, -128, 127);
    const int8_t *W1 = (const int8_t *)(bc_wblk + W_FC1);
    for (int o = 0; o < 32; o++) {
        int64_t acc = PB(P_FC1, o);
        for (int i = 0; i < 516; i++) acc += W1[o * 516 + i] * cat[i];
        h[o] = (int8_t)rq(acc, PM(P_FC1, o), PS(P_FC1, o), 0, 127);
    }
    const int8_t *W2 = (const int8_t *)(bc_wblk + W_FC2);
    int32_t lg[2];
    for (int o = 0; o < 2; o++) {
        int64_t acc = PB(P_FC2, o);
        for (int i = 0; i < 32; i++) acc += W2[o * 32 + i] * h[i];
        lg[o] = rq(acc, PM(P_FC2, o), PS(P_FC2, o), -32768, 32767);
        if (logits) logits[o] = lg[o];
    }
    return lg[1] > lg[0] ? 1 : 0;                                   // argmax (first maximum wins)
}
