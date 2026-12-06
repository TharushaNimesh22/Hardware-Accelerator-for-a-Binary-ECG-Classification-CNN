#!/usr/bin/env python3
"""
PC side: read the DE2-115 report over RS-232, save it, and plot ECG + detected beats.
    pip install pyserial matplotlib numpy
    python tools/uart_receiver.py --port COM5            (Windows)
    python tools/uart_receiver.py --port /dev/ttyUSB0    (Linux)
Settings: 115200 baud, 8N1, no flow control. Press KEY0 on the board (or this script sends 'r').
"""
import argparse, time, os
import numpy as np
import serial

p = argparse.ArgumentParser()
p.add_argument("--port", required=True); p.add_argument("--baud", type=int, default=115200)
p.add_argument("--ecg", default="data/ecg.npy", help="samples used to build the bitstream (for plotting)")
p.add_argument("--out", default="results"); p.add_argument("--no-plot", action="store_true")
a = p.parse_args()

ser = serial.Serial(a.port, a.baud, timeout=1)
time.sleep(0.2); ser.reset_input_buffer(); ser.write(b"r")     # trigger a run
print("waiting for board ... (press KEY0 if nothing appears)")
lines, section = [], None
while True:
    ln = ser.readline().decode(errors="replace").strip()
    if not ln: continue
    print(ln); lines.append(ln)
    if ln == "#END": break
ser.close()

os.makedirs(a.out, exist_ok=True)
stamp = time.strftime("%Y%m%d_%H%M%S")
open(f"{a.out}/report_{stamp}.txt", "w").write("\n".join(lines) + "\n")

beats, summary, perf = [], {}, {}
for ln in lines:
    if ln.startswith("#"): section = ln[1:]; continue
    if section == "BEATS" and ln[0].isdigit(): beats.append(ln.split(","))
    elif section == "SUMMARY" and "," in ln: k, v = ln.split(",", 1); summary[k] = v
    elif section == "PERF" and "," in ln: k, v = ln.split(",", 1); perf[k] = v
with open(f"{a.out}/beats_{stamp}.csv", "w") as f:
    f.write("beat,sample,time_ms,rr_ms,hr_bpm,flag\n" + "\n".join(",".join(b) for b in beats) + "\n")
print(f"\nsaved {a.out}/report_{stamp}.txt and beats_{stamp}.csv")

if not a.no_plot and os.path.exists(a.ecg) and beats:
    import matplotlib.pyplot as plt
    x = np.load(a.ecg); t = np.arange(len(x)) / 200.0
    idx = np.array([int(b[1]) for b in beats]); flags = [b[5] for b in beats]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
    ax1.plot(t, x / 200.0, lw=0.7, color="#333")
    for i, f in zip(idx, flags):
        ax1.plot(t[i], x[i] / 200.0, "v", color="#1a7f37" if f == "N" else "#cf222e", ms=7)
    ax1.set_ylabel("mV"); ax1.set_title(f"{summary.get('rhythm','')} | mean HR {summary.get('mean_hr_bpm','?')} bpm"
                                        f" | HW speed-up {perf.get('speedup_x','?')}x")
    hr = [int(b[4]) for b in beats[1:]]
    ax2.step(t[idx[1:]], hr, where="post"); ax2.set_ylabel("HR (bpm)"); ax2.set_xlabel("time (s)")
    plt.tight_layout(); plt.savefig(f"{a.out}/plot_{stamp}.png", dpi=120); plt.show()
