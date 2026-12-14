#!/usr/bin/env python3
"""LaTeX rows for the Algorithm 2 table of the v2 paper.
Usage: python table_pf.py [ex-pf.json | ex-pf-cgls.json]   (file in results/)"""
import json, os
import numpy as np

import sys
F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results",
                 sys.argv[1] if len(sys.argv) > 1 else "ex-pf.json")
d = json.load(open(F))
ETA = 0.1
COLS = ["TGDBEK", f"PF-a eta={ETA}", f"PF-s eta={ETA}", "TREABK"]


def fmt_cpu(c):
    return f"{c:.3f}" if c < 10 else f"{c:.2f}"


def cells(res, dense=False, trials=5):
    out = []
    best_it = min(r["it"] for k, r in res.items() if k in COLS and
                  (r["converged"] == trials if dense else r["reached"]))
    best_cpu = min(r["cpu"] for k, r in res.items() if k in COLS and
                   (r["converged"] == trials if dense else r["reached"]))
    for k in COLS:
        r = res[k]
        ok = r["converged"] == trials if dense else r["reached"]
        it = f"{r['it']:.1f}" if dense else f"{r['it']}"
        if not ok:
            it += (f"$^{{({r['converged']}/{trials})}}$" if dense else "$^\\dagger$")
        cpu = fmt_cpu(r["cpu"])
        if ok and r["it"] == best_it:
            it = f"\\textbf{{{it}}}"
        if ok and r["cpu"] == best_cpu:
            cpu = f"\\textbf{{{cpu}}}"
        out += [it, cpu]
    return " & ".join(out)


rows = []
for n, v in d["dense"]["per_n"].items():
    rows.append(f"Dense, $n={n}$ & " + cells(v["results"], dense=True) + r" \\")
rows.append(r"\midrule")
for name, v in d["sparse"]["problems"].items():
    rows.append(f"\\texttt{{{name.replace('_', chr(92) + '_')}}} & " + cells(v["results"]) + r" \\")
rows.append(r"\midrule")
for name, v in d["images"]["problems"].items():
    rows.append(f"{'Color' if name == 'color' else 'Gray'} image & " + cells(v["results"]) + r" \\")
print("\n".join(rows))

# extra facts for the text
print("\n% TREABK alphas:", {n: v["treabk_alpha"] for n, v in d["dense"]["per_n"].items()})
for part in ("sparse", "images"):
    for name, v in d[part]["problems"].items():
        r = v["results"]
        a, s = r[f"PF-a eta={ETA}"], r[f"PF-s eta={ETA}"]
        extra = f"  psnr a={a.get('psnr', float('nan')):.2f} s={s.get('psnr', float('nan')):.2f}" if "psnr" in a else ""
        print(f"% {name}: TREABK alpha={r['TREABK']['alpha']}  rse a={a['rse']:.2e} s={s['rse']:.2e}"
              f"  |U0|,|J0| a={a.get('U0')},{a.get('J0')} mean |U|,|J| a={a.get('mean_U', 0):.1f},{a.get('mean_J', 0):.1f}"
              f"  ms/it a={1e3*a['cpu']/a['it']:.1f} TGDBEK ms/it={1e3*r['TGDBEK']['cpu']/r['TGDBEK']['it']:.1f}{extra}")
for n, v in d["dense"]["per_n"].items():
    r = v["results"]; a = r[f"PF-a eta={ETA}"]
    print(f"% dense {n}: ms/it a={1e3*a['cpu']/a['it']:.2f}  TGDBEK ms/it={1e3*r['TGDBEK']['cpu']/r['TGDBEK']['it']:.1f}"
          f"  TREABK ms/it={1e3*r['TREABK']['cpu']/r['TREABK']['it']:.2f}")
