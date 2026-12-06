#!/usr/bin/env python3
"""
Step 4.4: collect the Quartus results of the P sweep into tables.

Usage (from the ecg_soc folder, after quartus_sweep_p.tcl and/or cnn/quartus/sweep_p.tcl):
    python tools/collect_dse.py [--dse dse] [--md dse_results.md]

Reads dse/cnn_P<P>/ (stand-alone CNN accelerator) and dse/soc_P<P>/ (complete SoC):
  *.fit.summary : logic elements, registers, memory bits, 9-bit multipliers
  *.fit.rpt     : M9K count; for the SoC also the cnn_accel row of "Resource Utilization by Entity"
  *.sta.rpt     : Fmax (Slow 1200mV 85C) and worst setup slack
Cycles per beat come from step 4.3 (tb_accel, override with --cycles "1:147331,2:73889,...").
"""
import argparse, glob, os, re

CYCLES_43 = {1: 147331, 2: 73889, 4: 37191, 8: 18981, 16: 10278}
SW_CNN = 10_831_810            # software CNN cycles/beat, board measurement (step 5.7)


def read(path):
    try:
        return open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return ""


def num(s):
    return int(s.replace(",", "")) if s else None


def summary(txt, key):
    m = re.search(rf"^{re.escape(key)}\s*:\s*([\d,]+)", txt, re.M)
    return num(m.group(1)) if m else None


def m9k(fit):
    m = re.search(r";\s*M9Ks\s*;\s*([\d,]+)\s*/", fit)
    return num(m.group(1)) if m else None


def entity_row(fit, name):
    """cnn_accel row of 'Fitter Resource Utilization by Entity' -> LE, regs, mem bits, M9K, DSP"""
    for line in fit.splitlines():
        f = [c.strip() for c in line.split(";")]
        if len(f) > 3 and f[1].endswith(f"|{name}|"):
            vals = [re.match(r"[\d,]+", c) for c in f[2:]]
            vals = [num(v.group(0)) if v else None for v in vals]
            if len(vals) >= 6:
                return dict(le=vals[0], regs=vals[1], bits=vals[3], m9k=vals[4], dsp=vals[5])
    return None


def table(txt, title):
    """text of one report table: from its title to the next blank line after the table"""
    # the title also appears in the report's table of contents: use the table header line "; <title>"
    m = re.search(r"^;\s*" + re.escape(title) + r"\s*;", txt, re.M)
    if not m:
        return ""
    i = m.start()
    j = txt.find("\n\n", i)
    return txt[i:j if j > 0 else i + 3000]


def fmax_slack(sta):
    fm, sl = None, None
    t = table(sta, "Slow 1200mV 85C Model Fmax Summary")
    if t:
        rows = re.findall(r";\s*([\d.]+)\s*MHz\s*;\s*([\d.]+)\s*MHz\s*;\s*(\S+)", t)
        if rows:
            fm = min(float(r[1]) for r in rows)          # restricted Fmax, worst clock
    t = table(sta, "Slow 1200mV 85C Model Setup Summary")
    if t:
        rows = re.findall(r";\s*(\S+)\s*;\s*(-?[\d.]+)\s*;\s*(-?[\d.]+)\s*;", t)
        if rows:
            sl = min(float(r[1]) for r in rows)
    return fm, sl


def collect(dse, kind):
    res = {}
    for d in sorted(glob.glob(os.path.join(dse, f"{kind}_P*"))):
        P = int(re.search(r"_P(\d+)$", d).group(1))
        fs = read(next(iter(glob.glob(os.path.join(d, "*.fit.summary"))), ""))
        fr = read(next(iter(glob.glob(os.path.join(d, "*.fit.rpt"))), ""))
        st = read(next(iter(glob.glob(os.path.join(d, "*.sta.rpt"))), ""))
        fm, sl = fmax_slack(st)
        res[P] = dict(le=summary(fs, "Total logic elements"), regs=summary(fs, "Total registers"),
                      bits=summary(fs, "Total memory bits"), m9k=m9k(fr),
                      dsp=summary(fs, "Embedded Multiplier 9-bit elements"), fmax=fm, slack=sl,
                      cnn=entity_row(fr, "cnn_accel:cnn") if kind == "soc" else None)
    return res


def f(v, fmt="{:,}"):
    return "-" if v is None else fmt.format(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dse", default="dse")
    ap.add_argument("--md")
    ap.add_argument("--cycles")
    a = ap.parse_args()
    cyc = dict(CYCLES_43)
    if a.cycles:
        cyc.update({int(k): int(v) for k, v in (x.split(":") for x in a.cycles.split(","))})

    out = []
    cnn = collect(a.dse, "cnn")
    if cnn:
        b = cnn.get(1)
        out += ["### Stand-alone CNN accelerator (cnn_accel, virtual pins)", "",
                "| P | LE | regs | memory bits | M9K | DSP 9-bit | Fmax (MHz) | cycles/beat | speed-up vs P=1 | LE vs P=1 | speed-up / LE growth |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        for P, r in sorted(cnn.items()):
            sp = cyc[1] / cyc[P] if P in cyc else None
            lg = r["le"] / b["le"] if b and b["le"] and r["le"] else None
            out.append(f"| {P} | {f(r['le'])} | {f(r['regs'])} | {f(r['bits'])} | {f(r['m9k'])} | {f(r['dsp'])} | "
                       f"{f(r['fmax'], '{:.2f}')} | {f(cyc.get(P))} | {f(sp, '{:.1f} x')} | {f(lg, '{:.2f} x')} | "
                       f"{f(sp / lg if sp and lg else None, '{:.2f}')} |")
        out.append("")
    soc = collect(a.dse, "soc")
    if soc:
        out += ["### Complete SoC (de2_115_top, CNN_P = P)", "",
                "| P | LE | regs | memory bits | M9K | DSP 9-bit | Fmax (MHz) | setup slack @50 MHz (ns) | CNN LE | CNN M9K | CNN DSP | beats/s @50 MHz | vs SW CNN |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for P, r in sorted(soc.items()):
            c = r["cnn"] or {}
            bps = 50e6 / cyc[P] if P in cyc else None
            out.append(f"| {P} | {f(r['le'])} | {f(r['regs'])} | {f(r['bits'])} | {f(r['m9k'])} | {f(r['dsp'])} | "
                       f"{f(r['fmax'], '{:.2f}')} | {f(r['slack'], '{:.3f}')} | {f(c.get('le'))} | {f(c.get('m9k'))} | "
                       f"{f(c.get('dsp'))} | {f(bps, '{:,.0f}')} | {f(SW_CNN / cyc[P] if P in cyc else None, '{:.0f} x')} |")
        out.append("")
    if not out:
        raise SystemExit(f"no reports found in {a.dse}/cnn_P* or {a.dse}/soc_P*")
    text = "\n".join(out)
    print(text)
    if a.md:
        open(a.md, "w", encoding="utf-8").write(text + "\n")
        print(f"-> {a.md}")


if __name__ == "__main__":
    main()
