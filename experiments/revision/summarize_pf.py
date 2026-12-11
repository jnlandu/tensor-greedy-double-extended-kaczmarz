#!/usr/bin/env python3
"""Print the Algorithm 2 results of results/ex-pf.json as compact tables."""
import json, os, sys
import numpy as np

F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "ex-pf.json")
d = json.load(open(F))
ETAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def cell(r, dense=False, n_trials=5):
    if dense:
        mark = "" if r["converged"] == n_trials else f"({r['converged']}/{n_trials})"
        return f"{r['it']:6.0f}{mark:<5}{r['cpu']:6.2f}"
    mark = "" if r["reached"] else "†"
    ps = f" {r['psnr']:5.2f}dB" if "psnr" in r else ""
    return f"{r['it']:5d}{mark:<1} {r['cpu']:7.2f}s{ps}"


def sweep_table(title, results, dense=False):
    print(f"\n{title}")
    print(f"  {'':<8}" + "".join(f"{m:>22}" for m in ("PF-a", "PF-s")))
    for eta in ETAS:
        row = [cell(results[f"{m} eta={eta}"], dense) for m in ("PF-a", "PF-s")]
        print(f"  eta={eta:<4}" + "".join(f"{c:>22}" for c in row))
    for m in ("TGDBEK", "TREABK"):
        par = f"eta={results[m].get('eta')}" if m == "TGDBEK" else f"alpha={results[m].get('alpha')}"
        print(f"  {m:<8}{cell(results[m], dense):>22}   ({par})")


if "dense" in d:
    for n, v in d["dense"]["per_n"].items():
        r = v["results"]
        for m in r:
            r[m]["alpha"] = v["treabk_alpha"] if m == "TREABK" else None
            r[m]["eta"] = 0.6 if m == "TGDBEK" else None
        sweep_table(f"dense n={n}  (mean IT, (converged/5), mean CPU s)", r, dense=True)
for part in ("sparse", "images"):
    if part in d:
        for name, v in d[part]["problems"].items():
            sweep_table(f"{name} {tuple(v['shape'])}", v["results"])
