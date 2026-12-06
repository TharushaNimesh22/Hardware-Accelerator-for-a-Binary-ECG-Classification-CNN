#!/usr/bin/env python3
"""
Convert a recorded ECG into the memory image used by the FPGA (data/ecg.hex).

Memory image format (one 32-bit word per line, $readmemh format, 16384 words):
    word 0      : number of samples N
    word 1..N   : samples, signed 16-bit in the low half (sign-extended)

Sources:
    --mitdb 100            MIT-BIH record from PhysioNet (needs `pip install wfdb` + internet)
    --mitdb 233 --mitdb-dir ../model/mitdb   use a local copy (e.g. the one the notebook downloaded)
    --start 60             start the segment 60 s into the record (default 0)
    --csv file.csv --fs 360 [--col 0] [--units mV|adc]
    --synthetic --hr 75    synthetic ECG (needs `pip install neurokit2`)

Everything is resampled to 200 Hz and scaled to 200 ADC units / mV (MIT-BIH style).
Also writes data/ecg.npy (samples) and data/expected_peaks.txt (golden-model output).
"""
import argparse, os, sys
import numpy as np
from scipy.signal import resample_poly
from fractions import Fraction

sys.path.insert(0, os.path.dirname(__file__))
from pt_golden import pan_tompkins

FS_OUT = 200
DEPTH = 16384           # words in ECG RAM (must match rtl/soc.v)
MAX_SAMPLES = DEPTH - 1


def load(args):
    if args.mitdb:
        import wfdb
        if args.mitdb_dir:
            path = os.path.join(args.mitdb_dir, args.mitdb)
            rec, ann = wfdb.rdrecord(path), wfdb.rdann(path, "atr")
        else:
            rec = wfdb.rdrecord(args.mitdb, pn_dir="mitdb")
            ann = wfdb.rdann(args.mitdb, "atr", pn_dir="mitdb")
        ch = rec.sig_name.index("MLII") if "MLII" in rec.sig_name else 0   # same lead as training
        args.ann = (ann.sample, ann.symbol)
        return rec.p_signal[:, ch], rec.fs, "mV"
    if args.csv:
        sig = np.loadtxt(args.csv, delimiter=",", usecols=[args.col], skiprows=args.skip)
        return sig, args.fs, args.units
    if args.synthetic:
        import neurokit2 as nk
        sig = nk.ecg_simulate(duration=args.seconds, sampling_rate=500, heart_rate=args.hr,
                              heart_rate_std=args.hr_std, noise=0.02, random_state=args.seed)
        return sig, 500, "mV"
    sys.exit("choose --mitdb, --csv or --synthetic")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mitdb"); p.add_argument("--csv")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--fs", type=float, default=360); p.add_argument("--col", type=int, default=0)
    p.add_argument("--skip", type=int, default=0); p.add_argument("--units", default="mV")
    p.add_argument("--hr", type=float, default=75); p.add_argument("--hr-std", type=float, default=3)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--seconds", type=float, default=60, help="max seconds to keep")
    p.add_argument("--start", type=float, default=0, help="segment start (seconds into the record)")
    p.add_argument("--mitdb-dir", default=None, help="folder with a local MIT-BIH copy")
    p.add_argument("--out", default="data")
    args = p.parse_args()

    sig, fs, units = load(args)
    if units == "adc":                       # assume MIT-BIH style 200 adu/mV, zero ~1024
        sig = (sig - np.median(sig)) / 200.0
    frac = Fraction(FS_OUT / fs).limit_denominator(1000)
    x = resample_poly(sig, frac.numerator, frac.denominator)
    x = np.clip(np.round((x - np.median(x)) * 200.0), -2047, 2047).astype(np.int32)
    s0 = int(args.start * FS_OUT)
    x = x[s0: s0 + min(MAX_SAMPLES, int(args.seconds * FS_OUT))]

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "ecg.hex"), "w") as f:
        f.write(f"{len(x):08x}\n")
        for v in x:
            f.write(f"{int(v) & 0xffffffff:08x}\n")
        for _ in range(DEPTH - 1 - len(x)):
            f.write("00000000\n")
    np.save(os.path.join(args.out, "ecg.npy"), x)
    ann = getattr(args, "ann", None)
    if ann is not None:      # beat annotations of the segment, as 200 Hz sample indices in ECG RAM order
        AAMI = {**{c: "N" for c in "NLRej"}, **{c: "S" for c in "AaJS"}, "V": "V", "E": "V", "F": "F",
                "/": "Q", "f": "Q", "Q": "Q"}
        with open(os.path.join(args.out, "annotations.csv"), "w") as f:
            f.write("sample,symbol,aami\n")
            for smp, sym in zip(*ann):
                i = int(round(smp * FS_OUT / fs)) - s0
                if 0 <= i < len(x) and sym in AAMI:
                    f.write(f"{i},{sym},{AAMI[sym]}\n")
    peaks = pan_tompkins([int(v) for v in x])
    np.savetxt(os.path.join(args.out, "expected_peaks.txt"), peaks, fmt="%d")
    print(f"{len(x)} samples ({len(x)/FS_OUT:.1f} s) -> {args.out}/ecg.hex ; "
          f"golden model finds {len(peaks)} beats")


if __name__ == "__main__":
    main()
