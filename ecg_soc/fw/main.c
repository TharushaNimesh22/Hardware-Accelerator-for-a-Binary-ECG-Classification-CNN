// ECG interpreter firmware for PicoRV32 on DE2-115
// Step 5.1: ONE shared memory (docs/integration_plan.md): ECG as 2 x int16 per word in the ring
//           buffer at 0x1_8000, record header at 0x1_2800, CNN weights read from the shared
//           weight block at 0x0_C000 (beatcnn_shm.c), program/stack in 0x0_0000-0x0_BFFF.
// Step 5.2: the Pan-Tompkins accelerator is a shared-memory master: it reads the packed ECG
//           ring itself and writes the R-peaks to the peak list at 0x1_2000 (PK_LIST[]).
// Step 5.3: CNN accelerator at 0x4000_0000. At boot the CPU starts LOAD_WEIGHTS (the weight
//           block moves from shared memory into the accelerator ONCE). The first Pan-Tompkins
//           run is started while the weights are still loading, so both accelerators use
//           port B at the same time: this tests the arbiter (Pan-Tompkins has priority).
// Step 5.4: CNN driver. Every detected beat gets an 8-word descriptor in shared memory
//           (n_R + 4 RR features); one RUN_BATCH command classifies up to 64 beats; the
//           accelerator writes logits, cycles and status back into the descriptors.
//           The first CNN_SW_CHECK beats are also classified by the software CNN and compared.
// Step 5.5: #SYSTEM section - end-to-end cycles per record (Pan-Tompkins, descriptor set-up,
//           CNN), shared-memory transfers per source, and the comparison with all-software and
//           with the step-2 system (HW Pan-Tompkins + SW CNN). UART printing is not counted.
//  1. runs the Pan-Tompkins accelerator on the ECG record in shared memory
//  2. runs the same algorithm in software (for verification + speed-up figure)
//  3. interprets the beats (HR, RR, HRV, rhythm flags) and reports over UART
//  Step 2.3: CNN self-test - runs the int8 CNN (beatcnn_ref.c) on the exported test
//            vectors and checks every logit against the Python integer model
#include <stdint.h>

//  build options 
// CNN_RUN_SELFTEST  1 = classify the test vectors in test_vectors.h first (step 2.3)
// CNN_SELFTEST_ONLY 1 = stop after the self-test (fast simulation of step 2.3)
// CNN_SW_CHECK      number of beats ALSO classified by the software CNN and compared with the
//                   accelerator (each costs ~11 M cycles = minutes of ModelSim).
//                   0 = no software check, -1 = check every beat (use -1 on the board).
//                   The accelerator always classifies every beat.
#define CNN_RUN_SELFTEST  0
#define CNN_SELFTEST_ONLY 0
#ifndef CNN_SW_CHECK                 // can also be set from the command line: make SWCHECK=-1
#define CNN_SW_CHECK      1          // simulation: 1 (measures the SW cycles/beat); board: -1
#endif

#define CNN_NCLS 2                 // N, ABN
#if CNN_RUN_SELFTEST
#include "test_vectors.h"          // made by make_test_vectors.py (only needed for the self-test)
#endif

// CNN in software (beatcnn_shm.c): reads its weights from the shared-memory weight block,
// the same single copy the CNN accelerator uses.
int beatcnn_classify(const int16_t *window, const int32_t *rr, int32_t *logits);

#define REG(a)      (*(volatile uint32_t *)(a))
#define ECG16       ((volatile int16_t *)0x00018000)   // ECG ring buffer: sample n = ECG16[n & 0x3FFF]
#define REC_N       REG(0x00012800)                     // record header: number of samples
#define REC_FIRST   REG(0x00012804)                     //                first sample number
#define UART_DATA   REG(0x20000000)
#define UART_STAT   REG(0x20000004)
#define LEDR        REG(0x20000010)
#define LEDG        REG(0x20000014)
#define ACC_BASE    0x30000000
#define ACC_CTRL    REG(ACC_BASE + 0x00)
#define ACC_STATUS  REG(ACC_BASE + 0x04)
#define ACC_SRC     REG(ACC_BASE + 0x08)
#define ACC_LEN     REG(ACC_BASE + 0x0C)
#define ACC_NPEAKS  REG(ACC_BASE + 0x10)
#define ACC_CYCLES  REG(ACC_BASE + 0x14)
#define ACC_PEAK_ADDR REG(ACC_BASE + 0x20)   // word address of the peak list in shared memory
#define ACC_RING_BASE REG(ACC_BASE + 0x24)   // word address of the ECG ring
#define ACC_RING_MASK REG(ACC_BASE + 0x28)   // ring words - 1
#define ACC_READS   REG(ACC_BASE + 0x2C)
#define ACC_WRITES  REG(ACC_BASE + 0x30)
#define ACC_STALLS  REG(ACC_BASE + 0x34)
#define CNN_BASE      0x40000000
#define CNN_CTRL      REG(CNN_BASE + 0x00)   // bit0 LOAD_WEIGHTS, bit1 RUN_BATCH
#define CNN_STATUS    REG(CNN_BASE + 0x04)   // bit0 busy, bit1 done, bit2 weights_valid, bit3 err
#define CNN_WBLK      REG(CNN_BASE + 0x08)   // word address of the weight block
#define CNN_DESC      REG(CNN_BASE + 0x0C)
#define CNN_COUNT     REG(CNN_BASE + 0x10)
#define CNN_RING_BASE REG(CNN_BASE + 0x14)
#define CNN_RING_MASK REG(CNN_BASE + 0x18)
#define CNN_CYCLES    REG(CNN_BASE + 0x20)
#define CNN_READS     REG(CNN_BASE + 0x24)
#define CNN_WRITES    REG(CNN_BASE + 0x28)
#define CNN_MACS      REG(CNN_BASE + 0x2C)
#define CNN_STALLS    REG(CNN_BASE + 0x30)
#define ARB_CONFLICTS REG(0x20000020)        // cycles where both accelerators wanted port B
#define WBLK_WORDS    5154                   // size of the weight block (interface_spec.md)
#define PK_LIST     ((volatile uint32_t *)0x00012000)   // R-peak list (written by Pan-Tompkins)

#define FS        200
#define MAXPK     512
#define LEARN     400
#define REFRACT   40
#define DELAY     38

//  UART helpers
static void uputc(char c) { while (UART_STAT & 1) { } UART_DATA = (uint8_t)c; }
static void uputs(const char *s) { while (*s) { if (*s == '\n') uputc('\r'); uputc(*s++); } }
static void uputu(uint32_t v) {
    char b[11]; int i = 0;
    do { b[i++] = '0' + v % 10; v /= 10; } while (v);
    while (i) uputc(b[--i]);
}
static void uputi(int32_t v) { if (v < 0) { uputc('-'); uputu((uint32_t)(-v)); } else uputu((uint32_t)v); }
static int ugetc(void) { while (!(UART_STAT & 2)) { } return UART_DATA & 0xff; }
static inline uint32_t rdcycle(void) { uint32_t c; __asm__ volatile ("rdcycle %0" : "=r"(c)); return c; }

//  software Pan-Tompkins
// Bit-exact with rtl/pan_tompkins_accel.v and tools/pt_golden.py
static int32_t xb[16], ub[64], wb[8], qb[64];
static int sw_peaks[MAXPK];

static int sw_pan_tompkins(const volatile int16_t *x, int len, int *peaks) {
    int32_t y1_d1 = 0, y1_d2 = 0, s = 0, qsum = 0;
    int32_t learn_max = 0, spki = 0, npki = 0, cur_max = 0, prev = 0;
    int cur_idx = 0, last_idx = 0, have_last = 0, rising = 0, np = 0;
    int rr_avg = 0, rr_valid = 0, cand_idx = 0, cand_valid = 0, pend = 0, pki_p = 0;
    int32_t cand_amp = 0, pk_p = 0;
    for (int i = 0; i < 16; i++) xb[i] = 0;
    for (int i = 0; i < 64; i++) { ub[i] = 0; qb[i] = 0; }
    for (int i = 0; i < 8;  i++) wb[i] = 0;

    for (int n = 0; n < len; n++) {
        xb[n & 15] = x[n];
        int32_t y1 = 2 * y1_d1 - y1_d2 + xb[n & 15] - 2 * xb[(n - 6) & 15] + xb[(n - 12) & 15];
        y1_d2 = y1_d1; y1_d1 = y1;

        ub[n & 63] = y1;
        s += y1 - ub[(n - 32) & 63];
        int32_t hp = (32 * ub[(n - 16) & 63] - s) >> 5;

        wb[n & 7] = hp;
        int32_t d = (2 * hp + wb[(n - 1) & 7] - wb[(n - 3) & 7] - 2 * wb[(n - 4) & 7]) >> 3;
        d >>= 2;
        if (d > 16383) d = 16383; else if (d < -16383) d = -16383;

        int32_t q = (d * d) >> 3;
        qb[n & 63] = q;
        qsum += q - qb[(n - 32) & 63];
        int32_t m = qsum >> 5;

        if (n < LEARN) {
            if (m > learn_max) learn_max = m;
            if (n == LEARN - 1) { spki = learn_max >> 1; npki = learn_max >> 3; }
        }
        int32_t thr = npki + ((spki - npki) >> 2);
        int rr_lim = rr_avg + (rr_avg >> 1) + (rr_avg >> 3);       // ~1.66 x RR average
        int sb = have_last && rr_valid && cand_valid && (n - last_idx > rr_lim) &&
                 (cand_amp > (thr >> 1)) && (cand_idx - last_idx > REFRACT);
        int acc = 0, a_idx = 0, a_sh = 3; int32_t a_amp = 0;
        if (sb) { acc = 1; a_idx = cand_idx; a_amp = cand_amp; a_sh = 2; }   // searchback
        else if (pend) {
            pend = 0;
            if (pk_p > thr) {
                if (!have_last || pki_p - last_idx > REFRACT) { acc = 1; a_idx = pki_p; a_amp = pk_p; }
            } else {
                npki += (pk_p - npki) >> 3;
                if (!cand_valid || pk_p > cand_amp) { cand_amp = pk_p; cand_idx = pki_p; cand_valid = 1; }
            }
        }
        if (acc) {
            if (np < MAXPK) peaks[np++] = a_idx - DELAY;
            if (have_last) {
                int rr = a_idx - last_idx;
                rr_avg = rr_valid ? rr_avg + ((rr - rr_avg) >> 3) : rr;
                rr_valid = 1;
            }
            last_idx = a_idx; have_last = 1; cand_valid = 0;
            spki += (a_amp - spki) >> a_sh;
        }
        // local-maximum tracking on the MWI signal
        if (rising) {
            if (m > cur_max) { cur_max = m; cur_idx = n; }
            else if (m < cur_max - (cur_max >> 2)) {
                rising = 0;
                if (n >= LEARN) { pend = 1; pk_p = cur_max; pki_p = cur_idx; }
            }
        } else if (m > prev) { rising = 1; cur_max = m; cur_idx = n; }
        prev = m;
    }
    return np;
}

//  interpretation
static int pk[MAXPK];

static void interpret(int np) {
    uputs("#BEATS\nbeat,sample,time_ms,rr_ms,hr_bpm,flag\n");
    uint32_t sum_rr = 0, min_hr = 999, max_hr = 0, n_rr = 0, n_irreg = 0;
    uint32_t sum_sq_diff = 0;               // fits: (1000 ms)^2 * 512 < 2^32
    int prev_rr = 0;
    for (int i = 0; i < np; i++) {
        int rr = (i > 0) ? (pk[i] - pk[i - 1]) * (1000 / FS) : 0;   // ms
        int hr = (rr > 0) ? 60000 / rr : 0;
        const char *flag = "N";
        if (i > 1) {
            int avg = (int)(sum_rr / n_rr);
            if (rr < (avg * 80) / 100)       { flag = "PREMATURE"; n_irreg++; }
            else if (rr > (avg * 150) / 100) { flag = "PAUSE";     n_irreg++; }
            int dd = rr - prev_rr; sum_sq_diff += (uint32_t)(dd * dd);
        }
        if (rr > 0) {
            sum_rr += rr; n_rr++;
            if ((uint32_t)hr < min_hr) min_hr = hr;
            if ((uint32_t)hr > max_hr) max_hr = hr;
            prev_rr = rr;
        }
        uputu(i); uputc(','); uputu(pk[i]); uputc(','); uputu(pk[i] * (1000 / FS)); uputc(',');
        uputu(rr); uputc(','); uputu(hr); uputc(','); uputs(flag); uputc('\n');
    }
    if (n_rr < 2) { uputs("#SUMMARY\nresult,too few beats detected\n"); return; }

    uint32_t mean_rr = sum_rr / n_rr;
    uint32_t mean_hr = 60000 / mean_rr;
    // RMSSD (ms): integer square root of mean squared successive difference
    uint32_t msd = sum_sq_diff / (n_rr - 1), r = 0;
    for (uint32_t b = 1u << 30; b; b >>= 2) { if (r + b <= msd) { msd -= r + b; r = (r >> 1) + b; } else r >>= 1; }
    uint32_t rmssd = r;

    const char *rhythm;
    if (rmssd * 100 > mean_rr * 12 && n_irreg * 5 > n_rr) rhythm = "IRREGULAR rhythm - possible atrial fibrillation";
    else if (n_irreg > 0)  rhythm = (mean_hr > 100) ? "Sinus tachycardia with ectopic beats" :
                                    (mean_hr < 60)  ? "Sinus bradycardia with ectopic beats" :
                                                      "Normal sinus rhythm with ectopic beats";
    else if (mean_hr > 100) rhythm = "Sinus tachycardia";
    else if (mean_hr < 60)  rhythm = "Sinus bradycardia";
    else                    rhythm = "Normal sinus rhythm";

    uputs("#SUMMARY\n");
    uputs("beats,");        uputu(np);      uputc('\n');
    uputs("mean_hr_bpm,");  uputu(mean_hr); uputc('\n');
    uputs("min_hr_bpm,");   uputu(min_hr);  uputc('\n');
    uputs("max_hr_bpm,");   uputu(max_hr);  uputc('\n');
    uputs("mean_rr_ms,");   uputu(mean_rr); uputc('\n');
    uputs("rmssd_ms,");     uputu(rmssd);   uputc('\n');
    uputs("irregular_beats,"); uputu(n_irreg); uputc('\n');
    uputs("rhythm,");       uputs(rhythm);  uputc('\n');
    LEDR = mean_hr;                          // heart rate in binary on red LEDs
}

#if CNN_RUN_SELFTEST
// ---------- CNN self-test (step 2.3)
// Classifies each test beat with the C model on the PicoRV32 and compares the logits and the
// class bit-exactly with the Python integer model. Also measures the cycles per beat.
static int cnn_selftest(void) {
    uputs("\n#CNN_SELFTEST\n");
    uputs("vec,label,pred,exp_pred,");
    for (int o = 0; o < TV_NCLS; o++) { uputs("logit"); uputu(o); uputc(','); }
    for (int o = 0; o < TV_NCLS; o++) { uputs("exp"); uputu(o); uputc(','); }
    uputs("cycles,result\n");

    int pass = 0;
    uint32_t cyc_sum = 0, cyc_min = 0xffffffffu, cyc_max = 0;
    for (int n = 0; n < TV_N; n++) {
        int32_t lg[TV_NCLS];
        uint32_t t0 = rdcycle();
        int p = beatcnn_classify(&TV_WIN[n * 128], &TV_RR[n * 4], lg);
        uint32_t cyc = rdcycle() - t0;

        int ok = (p == TV_PRED[n]);
        for (int o = 0; o < TV_NCLS; o++) ok &= (lg[o] == TV_LOGITS[n * TV_NCLS + o]);
        pass += ok;
        cyc_sum += cyc;
        if (cyc < cyc_min) cyc_min = cyc;
        if (cyc > cyc_max) cyc_max = cyc;

        uputu(n); uputc(','); uputu(TV_LABEL[n]); uputc(','); uputu(p); uputc(','); uputu(TV_PRED[n]); uputc(',');
        for (int o = 0; o < TV_NCLS; o++) { uputi(lg[o]); uputc(','); }
        for (int o = 0; o < TV_NCLS; o++) { uputi(TV_LOGITS[n * TV_NCLS + o]); uputc(','); }
        uputu(cyc); uputc(','); uputs(ok ? "PASS" : "FAIL"); uputc('\n');
    }
    uputs("#CNN_SUMMARY\n");
    uputs("vectors,");          uputu(TV_N);          uputc('\n');
    uputs("passed,");           uputu(pass);          uputc('\n');
    uputs("sw_cycles_avg,");    uputu(cyc_sum / TV_N); uputc('\n');
    uputs("sw_cycles_min,");    uputu(cyc_min);       uputc('\n');
    uputs("sw_cycles_max,");    uputu(cyc_max);       uputc('\n');
    uputs("selftest,");         uputs(pass == TV_N ? "PASS" : "FAIL"); uputc('\n');
    LEDG = (pass == TV_N) ? 0x1F0 : 0x100;       // LEDG4..7 on = CNN self-test passed
    return pass == TV_N;
}
#endif

// ----- CNN on every detected beat (step 2.5)
// For each R-peak found by Pan-Tompkins: take the 128-sample window from ECG RAM
// (48 before / 80 after the R-peak), compute the 4 integer RR ratios exactly like
// rr_features_int() in the notebook, and classify the beat with the software CNN.
#define SW_CNN_REF_CYCLES 10831810u   // software CNN, cycles/beat, measured on the board (step 5.7)
#define WIN_PRE   48
#define WIN_POST  80
#define RR_HIST   8
#define RR_LONG   32

static int16_t cnn_win[128];
static int32_t rr_hist[RR_LONG];          // last 32 previous RR intervals (ring buffer)

// ---- CNN accelerator driver (step 5.4)
#define DESC_WADDR 0x4600                                 // descriptor table (word address)
#define DESC       ((volatile uint32_t *)0x00011800)      // same, CPU byte address
#define DESC_MAX   64                                     // descriptors per batch

typedef struct { int i, r; int32_t pre, post, avg8, avg32, rr[4]; } beat_info_t;
static beat_info_t bi[DESC_MAX];

static struct {
    uint32_t beats, n_abn, batches, sw_checked, sw_match, not_done;
    uint32_t hw_cpu_cyc, hw_cnn_cyc, setup_cyc, reads, writes, stalls, macs, sw_cyc;
} cs;

// run the accelerator on nb descriptors, then read and print the results
static void cnn_run_batch(int nb) {
    CNN_DESC = DESC_WADDR; CNN_COUNT = nb;
    uint32_t t0 = rdcycle();
    CNN_CTRL = 2;                                          // RUN_BATCH (CPU is free from here)
    while (CNN_STATUS & 1) { }
    cs.hw_cpu_cyc += rdcycle() - t0;
    cs.hw_cnn_cyc += CNN_CYCLES; cs.reads += CNN_READS; cs.writes += CNN_WRITES;
    cs.stalls += CNN_STALLS;     cs.macs  += CNN_MACS;  cs.batches++;

    for (int b = 0; b < nb; b++) {
        volatile uint32_t *d = DESC + 8 * b;
        beat_info_t *p = &bi[b];
        uint32_t st = d[7], w5 = d[5];
        int cls = st & 1;
        int32_t lg[CNN_NCLS] = { (int16_t)(w5 & 0xFFFF), (int16_t)(w5 >> 16) };
        cs.not_done += !(st >> 31);
        cs.beats++; cs.n_abn += cls;

        const char *sw = "-";                               // software reference check
        if (CNN_SW_CHECK < 0 || (int)cs.sw_checked < CNN_SW_CHECK) {
            int32_t sl[CNN_NCLS];
            for (int k = 0; k < 128; k++) cnn_win[k] = ECG16[(p->r - WIN_PRE + k) & 0x3FFF];
            uint32_t s0 = rdcycle();
            int scls = beatcnn_classify(cnn_win, p->rr, sl);
            cs.sw_cyc += rdcycle() - s0;
            int ok = (scls == cls) && sl[0] == lg[0] && sl[1] == lg[1];
            cs.sw_checked++; cs.sw_match += ok;
            sw = ok ? "YES" : "NO";
        }
        uputu(p->i); uputc(','); uputu(p->r); uputc(','); uputu(p->r * (1000 / FS)); uputc(',');
        uputi(p->pre); uputc(','); uputi(p->post); uputc(','); uputi(p->avg8); uputc(','); uputi(p->avg32); uputc(',');
        for (int k = 0; k < 4; k++) { uputi(p->rr[k]); uputc(','); }
        uputs(cls ? "ABN" : "N"); uputc(',');
        uputi(lg[0]); uputc(','); uputi(lg[1]); uputc(',');
        uputu(d[6]); uputc(','); uputs(sw); uputc('\n');
    }
}

static void cnn_classify_beats(const int *peaks, int np, int len) {
    uputs("#CNN_BEATS\n");
    uputs("beat,sample,time_ms,pre_rr,post_rr,avg8,avg32,f0,f1,f2,f3,class,logit0,logit1,hw_cycles,sw_match\n");
    for (uint32_t *q = (uint32_t *)&cs; q < (uint32_t *)(&cs + 1); q++) *q = 0;
    uint32_t n_hist = 0;
    int nb = 0;
    int32_t s8 = 0, s32 = 0;              // running sums of the last 8 / 32 previous RR intervals
    uint32_t ts = rdcycle();
    // beats 1 .. np-2 have both a previous and a next beat (same as in training)
    for (int i = 1; i < np - 1; i++) {
        int r = peaks[i];
        int32_t pre  = peaks[i] - peaks[i - 1];
        int32_t post = peaks[i + 1] - peaks[i];
        // averages over PREVIOUS intervals only (the current one is excluded)
        // step 4.5: running sums (O(1) per beat) instead of re-adding up to 32 intervals,
        //           and a shift instead of a division once the history is full (sums are > 0)
        int32_t avg8 = pre, avg32 = pre;
        if (n_hist >= RR_LONG)     { avg8 = s8 >> 3; avg32 = s32 >> 5; }
        else if (n_hist >= RR_HIST) { avg8 = s8 >> 3; avg32 = s32 / (int32_t)n_hist; }
        else if (n_hist > 0)        { avg8 = s8 / (int32_t)n_hist; avg32 = s32 / (int32_t)n_hist; }
        // update the history: add the new interval, drop the ones leaving the 8 / 32 windows
        if (n_hist >= RR_HIST) s8  -= rr_hist[(n_hist - RR_HIST) & (RR_LONG - 1)];
        if (n_hist >= RR_LONG) s32 -= rr_hist[n_hist & (RR_LONG - 1)];
        s8 += pre; s32 += pre;
        rr_hist[n_hist & (RR_LONG - 1)] = pre; n_hist++;      // history includes every beat
        if (r - WIN_PRE < 0 || r + WIN_POST > len) continue;  // window must fit in the record

        // ---- descriptor: n_R + 4 RR features; results area cleared (status written last by the CNN)
        beat_info_t *p = &bi[nb];
        p->i = i; p->r = r; p->pre = pre; p->post = post; p->avg8 = avg8; p->avg32 = avg32;
        p->rr[0] = (pre * 256) / (avg8 > 0 ? avg8 : 1);
        p->rr[1] = (post * 256) / (avg8 > 0 ? avg8 : 1);
        p->rr[2] = (pre * 256) / (post > 0 ? post : 1);
        p->rr[3] = (pre * 256) / (avg32 > 0 ? avg32 : 1);
        volatile uint32_t *d = DESC + 8 * nb;
        d[0] = r;
        for (int k = 0; k < 4; k++) d[1 + k] = p->rr[k];
        d[5] = 0; d[6] = 0; d[7] = 0;
        if (++nb == DESC_MAX) {
            cs.setup_cyc += rdcycle() - ts;
            cnn_run_batch(nb); nb = 0;
            ts = rdcycle();
        }
    }
    cs.setup_cyc += rdcycle() - ts;
    if (nb) cnn_run_batch(nb);

    uint32_t nbt = cs.beats ? cs.beats : 1;
    int pass = cs.not_done == 0 && cs.sw_match == cs.sw_checked;
    uputs("#CNN_BEAT_SUMMARY\n");
    uputs("beats_classified,");   uputu(cs.beats);              uputc('\n');
    uputs("normal,");             uputu(cs.beats - cs.n_abn);   uputc('\n');
    uputs("abnormal,");           uputu(cs.n_abn);              uputc('\n');
    uputs("batches,");            uputu(cs.batches);            uputc('\n');
    uputs("desc_setup_cycles,");  uputu(cs.setup_cyc);          uputc('\n');
    uputs("hw_cpu_cycles,");      uputu(cs.hw_cpu_cyc);         uputc('\n');
    uputs("hw_cnn_cycles,");      uputu(cs.hw_cnn_cyc);         uputc('\n');
    uputs("hw_cycles_per_beat,"); uputu(cs.hw_cnn_cyc / nbt);   uputc('\n');
    uputs("hw_shm_reads,");       uputu(cs.reads);              uputc('\n');
    uputs("hw_shm_writes,");      uputu(cs.writes);             uputc('\n');
    uputs("hw_shm_stalls,");      uputu(cs.stalls);             uputc('\n');
    uputs("hw_macs,");            uputu(cs.macs);               uputc('\n');
    uputs("descriptors_not_done,"); uputu(cs.not_done);         uputc('\n');
    uputs("sw_checked,");         uputu(cs.sw_checked);         uputc('\n');
    uputs("sw_match,");           uputu(cs.sw_match);           uputc('\n');
    if (cs.sw_checked) {
        uint32_t swa = cs.sw_cyc / cs.sw_checked;
        uputs("sw_cycles_per_beat,"); uputu(swa);               uputc('\n');
        uputs("cnn_speedup_x,");      uputu(swa / (cs.hw_cnn_cyc / nbt)); uputc('\n');
    }
    uputs("hw_sw_cnn,");          uputs(pass ? "PASS" : "FAIL"); uputc('\n');
    if (pass) LEDG = LEDG | 0x8;                           // LEDG3 = CNN HW == SW
}

int main(void) {
    uint32_t led_st = 0;                       // self-test LEDs (LEDG4..8), kept during the run
#if CNN_RUN_SELFTEST
    led_st = cnn_selftest() ? 0x1F0 : 0x100;
#endif
#if CNN_SELFTEST_ONLY
    uputs("#END\n");
    for (;;) { }
#endif
    // ---- CNN accelerator: load the weights once (shared memory -> accelerator)
    CNN_WBLK = 0x3000; CNN_RING_BASE = 0x6000; CNN_RING_MASK = 0x1FFF;
    uint32_t tl0 = 0;
    int first = 1;

    for (;;) {
        LEDG = led_st;
        uputs("\n#ECG-ACCEL DE2-115 PicoRV32\n");
        int len = REC_N;
        uputs("samples,"); uputu(len); uputs("\nfs_hz,200\n");

        // ---- hardware run
        ACC_SRC = REC_FIRST; ACC_LEN = len;          // sample numbers (ring buffer)
        ACC_PEAK_ADDR = 0x4800; ACC_RING_BASE = 0x6000; ACC_RING_MASK = 0x1FFF;
        if (first) { tl0 = rdcycle(); CNN_CTRL = 1; }   // LOAD_WEIGHTS, overlapped with Pan-Tompkins
        uint32_t t0 = rdcycle();
        ACC_CTRL = 1;
        while (ACC_STATUS & 1) { }
        uint32_t t1 = rdcycle();
        int hw_n = ACC_NPEAKS;
        for (int i = 0; i < hw_n; i++) pk[i] = PK_LIST[i];   // R-peaks from shared memory
        LEDG = led_st | 1;

        if (first) {                             // ---- finish and report the weight load
            uint32_t pt_stalls = ACC_STALLS;
            while (CNN_STATUS & 1) { }
            uint32_t tl1 = rdcycle();
            uint32_t st = CNN_STATUS, rd = CNN_READS;
            int ok = (st & 4) && !(st & 8) && rd == WBLK_WORDS;
            uputs("#CNN_LOAD\n");
            uputs("cnn_status,");        uputu(st);             uputc('\n');
            uputs("weights_valid,");     uputu((st >> 2) & 1);  uputc('\n');
            uputs("load_cpu_cycles,");   uputu(tl1 - tl0);      uputc('\n');
            uputs("load_cnn_cycles,");   uputu(CNN_CYCLES);     uputc('\n');
            uputs("load_reads,");        uputu(rd);             uputc('\n');
            uputs("load_writes,");       uputu(CNN_WRITES);     uputc('\n');
            uputs("load_stalls,");       uputu(CNN_STALLS);     uputc('\n');
            uputs("pt_stalls,");         uputu(pt_stalls);      uputc('\n');
            uputs("arb_conflicts,");     uputu(ARB_CONFLICTS);  uputc('\n');
            uputs("load_check,");        uputs(ok ? "PASS" : "FAIL"); uputc('\n');
            if (ok) led_st |= 0x4;                 // LEDG2 = CNN weights loaded
            first = 0;
        }

        // ---- software run (same algorithm on the CPU)
        uint32_t t2 = rdcycle();
        int sw_n = sw_pan_tompkins(ECG16, len, sw_peaks);
        uint32_t t3 = rdcycle();

        int mism = (hw_n != sw_n);
        for (int i = 0; i < hw_n && i < sw_n; i++) mism += (pk[i] != sw_peaks[i]);

        uputs("#PERF\n");
        uputs("hw_cycles,");    uputu(t1 - t0);        uputc('\n');
        uputs("hw_core_cycles,"); uputu(ACC_CYCLES);   uputc('\n');
        uputs("hw_shm_reads,");  uputu(ACC_READS);     uputc('\n');
        uputs("hw_shm_writes,"); uputu(ACC_WRITES);    uputc('\n');
        uputs("hw_shm_stalls,"); uputu(ACC_STALLS);    uputc('\n');
        uputs("sw_cycles,");    uputu(t3 - t2);        uputc('\n');
        uputs("speedup_x,");    uputu((t3 - t2) / (t1 - t0)); uputc('\n');
        uputs("hw_sw_match,");  uputs(mism ? "NO" : "YES"); uputc('\n');
        if (!mism) LEDG = led_st | 3;

        uint32_t pt_cyc = t1 - t0, pt_rd = ACC_READS, pt_wr = ACC_WRITES, sw_pt = t3 - t2;
        interpret(hw_n);
        cnn_classify_beats(pk, hw_n, len);

        // ---- system performance (step 5.5); cycles of the processing only, UART output excluded
        uint32_t hw_tot  = pt_cyc + cs.setup_cyc + cs.hw_cpu_cyc;
        // SW CNN cycles/beat: measured in this run, or the board measurement of step 5.7
        uint32_t sw_beat = cs.sw_checked ? cs.sw_cyc / cs.sw_checked : SW_CNN_REF_CYCLES;
        uint32_t step2   = pt_cyc + cs.setup_cyc + cs.beats * sw_beat;     // HW PT + SW CNN
        uint32_t all_sw  = sw_pt  + cs.setup_cyc + cs.beats * sw_beat;     // SW PT + SW CNN
        uint32_t rec_us  = (uint32_t)len * (1000000 / FS);
        uint32_t hw_us   = hw_tot / 50;                                     // at 50 MHz
        uputs("#SYSTEM\n");
        uputs("record_samples,");     uputu(len);            uputc('\n');
        uputs("record_ms,");          uputu(rec_us / 1000);  uputc('\n');
        uputs("beats_detected,");     uputu(hw_n);           uputc('\n');
        uputs("beats_classified,");   uputu(cs.beats);       uputc('\n');
        uputs("cnn_batches,");        uputu(cs.batches);     uputc('\n');
        uputs("pt_cycles,");          uputu(pt_cyc);         uputc('\n');
        uputs("setup_cycles,");       uputu(cs.setup_cyc);   uputc('\n');
        uputs("cnn_cycles,");         uputu(cs.hw_cpu_cyc);  uputc('\n');
        uputs("total_cycles,");       uputu(hw_tot);         uputc('\n');
        uputs("total_us_at_50MHz,");  uputu(hw_us);          uputc('\n');
        uputs("faster_than_realtime_x,"); uputu(hw_us ? rec_us / hw_us : 0); uputc('\n');
        uputs("shm_reads_pt,");       uputu(pt_rd);          uputc('\n');
        uputs("shm_writes_pt,");      uputu(pt_wr);          uputc('\n');
        uputs("shm_reads_cnn,");      uputu(cs.reads);       uputc('\n');
        uputs("shm_writes_cnn,");     uputu(cs.writes);      uputc('\n');
        uputs("shm_transfers_total,"); uputu(pt_rd + pt_wr + cs.reads + cs.writes); uputc('\n');
        uputs("shm_weight_load_once,"); uputu(WBLK_WORDS);   uputc('\n');
        if (sw_beat) {
            uputs("sw_cnn_cycles_per_beat,"); uputu(sw_beat); uputc('\n');
            uputs("step2_cycles_est,");   uputu(step2);      uputc('\n');
            uputs("all_sw_cycles_est,");  uputu(all_sw);     uputc('\n');
            uputs("speedup_vs_step2_x,"); uputu(step2 / hw_tot);  uputc('\n');
            uputs("speedup_vs_all_sw_x,"); uputu(all_sw / hw_tot); uputc('\n');
        }
        uputs("#END\nsend 'r' to run again\n");
        while (ugetc() != 'r');
    }
}
