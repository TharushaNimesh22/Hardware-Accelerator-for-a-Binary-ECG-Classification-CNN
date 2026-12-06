#!/usr/bin/env python3
"""
Step 5.5: system performance table from one or more simulation / board logs.

Usage (from the ecg_soc folder):
    python tools/system_report.py sim/run_5_5_8s.log sim/run_5_5_60s.log [--mhz 50] [--md results_5_5.md]

Reads the #SYSTEM, #PERF, #CNN_LOAD and #CNN_BEAT_SUMMARY sections the firmware prints and
writes a markdown table (to the screen, and to --md if given).
"""
import argparse, os


def read_sections(path):
    sec, cur = {}, None
    for raw in open(path, encoding="utf-8", errors="replace"):
        line = raw.rstrip("\r\n")
        if line.startswith("# "):
            line = line[2:]
        line = line.strip()
        if line.startswith("#") and line[1:].replace("_", "").isalpha():
            cur = line[1:]; sec.setdefault(cur, {}); continue
        if cur and "," in line:
            k, v = line.split(",", 1)
            sec[cur][k] = v
    return sec


def num(d, k):
    try:
        return int(d.get(k, ""))
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--mhz", type=float, default=50.0)
    ap.add_argument("--md")
    a = ap.parse_args()

    cols = []
    for p in a.logs:
        s = read_sections(p)
        if "SYSTEM" not in s:
            raise SystemExit(f"{p}: no #SYSTEM section (step-5.5 firmware, run reached #END?)")
        S, P, B = s["SYSTEM"], s.get("PERF", {}), s.get("CNN_BEAT_SUMMARY", {})
        cols.append((os.path.basename(p), S, P, B))

    ms = lambda c: f"{c / (a.mhz * 1000):,.2f} ms" if c is not None else "-"
    ci = lambda c: f"{c:,}" if c is not None else "-"
    rows = [
        ("Record length", lambda S, P, B: f"{num(S,'record_ms')/1000:.1f} s ({num(S,'record_samples'):,} samples)"),
        ("Beats detected / classified", lambda S, P, B: f"{num(S,'beats_detected')} / {num(S,'beats_classified')}"),
        ("CNN batches (≤ 64 beats)", lambda S, P, B: str(num(S, 'cnn_batches'))),
        ("Pan-Tompkins (HW) cycles", lambda S, P, B: ci(num(S, 'pt_cycles'))),
        ("Descriptor set-up (CPU) cycles", lambda S, P, B: ci(num(S, 'setup_cycles'))),
        ("CNN (HW) cycles", lambda S, P, B: ci(num(S, 'cnn_cycles'))),
        ("CNN cycles per beat", lambda S, P, B: ci(num(B, 'hw_cycles_per_beat'))),
        ("**Total cycles (step 5)**", lambda S, P, B: f"**{ci(num(S,'total_cycles'))}**"),
        (f"**Total time @ {a.mhz:g} MHz**", lambda S, P, B: f"**{ms(num(S,'total_cycles'))}**"),
        ("Faster than real time", lambda S, P, B: f"{num(S,'record_ms')*1000 / (num(S,'total_cycles')/a.mhz):,.0f} x"),
        ("Step 2 (HW PT + SW CNN), est.", lambda S, P, B: f"{ci(num(S,'step2_cycles_est'))} ({ms(num(S,'step2_cycles_est'))})"),
        ("All software, est.", lambda S, P, B: f"{ci(num(S,'all_sw_cycles_est'))} ({ms(num(S,'all_sw_cycles_est'))})"),
        ("**Speed-up vs step 2**", lambda S, P, B: f"**{num(S,'step2_cycles_est')/num(S,'total_cycles'):.1f} x**" if num(S,'step2_cycles_est') else "-"),
        ("**Speed-up vs all software**", lambda S, P, B: f"**{num(S,'all_sw_cycles_est')/num(S,'total_cycles'):.1f} x**" if num(S,'all_sw_cycles_est') else "-"),
        ("Shared-memory reads PT / CNN", lambda S, P, B: f"{ci(num(S,'shm_reads_pt'))} / {ci(num(S,'shm_reads_cnn'))}"),
        ("Shared-memory writes PT / CNN", lambda S, P, B: f"{ci(num(S,'shm_writes_pt'))} / {ci(num(S,'shm_writes_cnn'))}"),
        ("Transfers per beat (CNN)", lambda S, P, B: f"{(num(S,'shm_reads_cnn')+num(S,'shm_writes_cnn'))/max(num(S,'beats_classified'),1):.1f}"),
        ("Weight load (once, at boot)", lambda S, P, B: f"{ci(num(S,'shm_weight_load_once'))} reads"),
        ("HW == SW (Pan-Tompkins / CNN)", lambda S, P, B: f"{P.get('hw_sw_match','-')} / {B.get('hw_sw_cnn','-')} ({B.get('sw_match','-')}/{B.get('sw_checked','-')} checked)"),
    ]
    out = ["| Quantity | " + " | ".join(c[0] for c in cols) + " |",
           "|---|" + "---|" * len(cols)]
    for name, f in rows:
        vals = []
        for _, S, P, B in cols:
            try:
                vals.append(f(S, P, B))
            except Exception:
                vals.append("-")
        out.append(f"| {name} | " + " | ".join(vals) + " |")
    text = "\n".join(out)
    print(text)
    if a.md:
        open(a.md, "w", encoding="utf-8").write(text + "\n")
        print(f"\n-> {a.md}")


if __name__ == "__main__":
    main()
