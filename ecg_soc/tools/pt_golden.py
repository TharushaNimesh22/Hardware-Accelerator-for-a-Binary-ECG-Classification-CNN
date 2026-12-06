"""
Bit-exact Python reference of the Pan-Tompkins accelerator (rtl/pan_tompkins_accel.v)
and of the software version in fw/main.c.  All three must produce identical peaks.

Input : signed integer samples at 200 Hz, ~200 ADC units per mV, clipped to +/-2047
Output: list of R-peak sample indices (already corrected for pipeline delay)
"""

LEARN = 400      # 2 s learning phase at 200 Hz
REFRACT = 40     # 200 ms refractory period
DELAY = 38       # approx. group delay LPF(5)+HPF(16)+DERIV(2)+MWI(15)


def sat(v, lim):
    return lim if v > lim else (-lim if v < -lim else v)


def pan_tompkins(x, debug=False):
    n_samp = len(x)
    xh = [0] * 13          # x[n-k], k = 0..12
    y1_d1 = y1_d2 = 0
    uh = [0] * 33          # LPF output history
    s = 0                  # moving sum of 32 LPF samples
    wh = [0] * 5           # HPF output history
    qh = [0] * 33          # squared history
    qsum = 0

    learn_max = 0
    spki = npki = 0
    rising = False
    cur_max = cur_idx = 0
    prev = 0
    last_idx = 0
    have_last = False
    rr_avg, rr_valid = 0, False
    cand_amp = cand_idx = 0
    cand_valid = False
    pend, pk_p, pki_p = False, 0, 0
    peaks = []
    trace = {"lpf": [], "hpf": [], "der": [], "sq": [], "mwi": []}

    for n in range(n_samp):
        # ---- stage 1: low-pass  y = 2y1 - y2 + x - 2x[n-6] + x[n-12]
        xh = [x[n]] + xh[:-1]
        y1 = 2 * y1_d1 - y1_d2 + xh[0] - 2 * xh[6] + xh[12]
        y1_d2, y1_d1 = y1_d1, y1
        # ---- stage 2: high-pass  hp = 32*u[n-16] - sum(u[n-31..n])
        uh = [y1] + uh[:-1]
        s = s + uh[0] - uh[32]
        hp = (32 * uh[16] - s) >> 5
        # ---- stage 3: derivative  (2w + w1 - w3 - 2w4)/8, then scale
        wh = [hp] + wh[:-1]
        d = (2 * wh[0] + wh[1] - wh[3] - 2 * wh[4]) >> 3
        ds = sat(d >> 2, 16383)
        # ---- stage 4: squaring
        q = (ds * ds) >> 3
        # ---- stage 5: moving-window integration (32 samples = 160 ms)
        qh = [q] + qh[:-1]
        qsum = qsum + qh[0] - qh[32]
        m = qsum >> 5
        if debug:
            for k, v in zip(trace, (y1, hp, ds, q, m)):
                trace[k].append(v)

        # ---- stage 6: adaptive-threshold peak detector with searchback
        if n < LEARN:
            learn_max = max(learn_max, m)
            if n == LEARN - 1:
                spki = learn_max >> 1
                npki = learn_max >> 3

        thr = npki + ((spki - npki) >> 2)
        rr_lim = rr_avg + (rr_avg >> 1) + (rr_avg >> 3)          # ~1.66 x RR average
        sb = (have_last and rr_valid and cand_valid and n - last_idx > rr_lim
              and cand_amp > (thr >> 1) and cand_idx - last_idx > REFRACT)
        acc = None
        if sb:                                                     # missed beat: take best noise peak
            acc = (cand_idx, cand_amp, 2)
        elif pend:                                                 # classify the pending peak
            pend = False
            if pk_p > thr:
                if (not have_last) or (pki_p - last_idx > REFRACT):
                    acc = (pki_p, pk_p, 3)
            else:
                npki = npki + ((pk_p - npki) >> 3)
                if (not cand_valid) or pk_p > cand_amp:
                    cand_amp, cand_idx, cand_valid = pk_p, pki_p, True
        if acc:
            idx, amp, sh = acc
            peaks.append(idx - DELAY)
            if have_last:
                rr = idx - last_idx
                rr_avg = rr_avg + ((rr - rr_avg) >> 3) if rr_valid else rr
                rr_valid = True
            last_idx, have_last = idx, True
            spki = spki + ((amp - spki) >> sh)
            cand_valid = False

        # local-maximum tracking on the MWI signal
        if rising:
            if m > cur_max:
                cur_max, cur_idx = m, n
            elif m < cur_max - (cur_max >> 2):
                rising = False
                if n >= LEARN:
                    pend, pk_p, pki_p = True, cur_max, cur_idx
        else:
            if m > prev:
                rising, cur_max, cur_idx = True, m, n
        prev = m

    return (peaks, trace) if debug else peaks


if __name__ == "__main__":
    import sys
    import numpy as np
    d = np.load(sys.argv[1] if len(sys.argv) > 1 else "data/ecg.npy")
    pk = pan_tompkins([int(v) for v in d])
    print(len(pk), "peaks:", pk[:20], "...")
