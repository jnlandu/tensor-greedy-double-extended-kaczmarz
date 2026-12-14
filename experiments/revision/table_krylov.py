#!/usr/bin/env python3
"""LaTeX rows for the t-CGLS / direct-solve table (tab:krylov) of the v2 paper.

Reads results/ex-pf-cgls.json (revision_pf.py --baselines), where TGDBEK,
Algorithm 2 (all eta, both steps), t-CGLS and the direct solve were run in the same
session. Columns: TGDBEK (eta of the tables) IT, CPU | Algorithm 2 with the eta and
step of smallest CPU among the runs that reach the tolerance: eta^step, IT, CPU |
t-CGLS IT, CPU | Direct CPU.
"""
import json, os, sys

F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results",
                 sys.argv[1] if len(sys.argv) > 1 else "ex-pf-cgls.json")
d = json.load(open(F))
TRIALS = d["dense"]["setup"]["trials"] if "dense" in d else 5


def cpu(c):
    return f"{c:.3f}" if c < 10 else f"{c:.2f}"


def ok(r, dense):
    return r["converged"] == TRIALS if dense else r["reached"]


def it(r, dense):
    s = f"{r['it']:.1f}" if dense else f"{r['it']}"
    return s if ok(r, dense) else s + "$^\\dagger$"


def best_pf(res, dense):
    cand = [(r["cpu"], k) for k, r in res.items() if k.startswith("PF-") and ok(r, dense)]
    if not cand:
        return None
    c, k = min(cand)
    step = "a" if k.startswith("PF-a") else "s"
    return k, float(k.split("=")[1]), step


def row(label, res, dense):
    tg, cg, di = res["TGDBEK"], res["t-CGLS"], res["Direct"]
    b = best_pf(res, dense)
    if b:
        k, eta, step = b
        pf = f"${eta:g}^{{\\rm {step}}}$ & {it(res[k], dense)} & {cpu(res[k]['cpu'])}"
    else:
        pf = "-- & -- & --"
    return (f"{label} & {it(tg, dense)} & {cpu(tg['cpu'])} & {pf} & {it(cg, dense)} & "
            f"{cpu(cg['cpu'])} & {cpu(di['cpu'])} \\\\")


rows = []
if "dense" in d:
    for n, v in d["dense"]["per_n"].items():
        rows.append(row(f"Dense, $n={n}$", v["results"], True))
    rows.append(r"\midrule")
if "sparse" in d:
    for name, v in d["sparse"]["problems"].items():
        rows.append(row(f"\\texttt{{{name.replace('_', chr(92) + '_')}}}", v["results"], False))
    rows.append(r"\midrule")
if "images" in d:
    for name, v in d["images"]["problems"].items():
        rows.append(row(f"{'Color' if name == 'color' else 'Gray'} image", v["results"], False))
print("\n".join(rows))

# facts for the text: CPU ratio best Alg. 2 / t-CGLS, and Alg. 2 eta = 0.1 / t-CGLS
print()
for part, dense in (("dense", True), ("sparse", False), ("images", False)):
    if part not in d:
        continue
    items = d[part]["per_n"].items() if dense else d[part]["problems"].items()
    for name, v in items:
        res = v["results"]
        b = best_pf(res, dense)
        cg = res["t-CGLS"]["cpu"]
        r01 = min(res["PF-a eta=0.1"]["cpu"], res["PF-s eta=0.1"]["cpu"])
        s = f"% {part} {name}: best/CGLS = {res[b[0]]['cpu'] / cg:.1f}" if b else f"% {part} {name}: no PF run converged"
        print(s + f"   eta0.1/CGLS = {r01 / cg:.1f}   TGDBEK/CGLS = {res['TGDBEK']['cpu'] / cg:.1f}"
              f"   Direct/CGLS = {res['Direct']['cpu'] / cg:.2f}")
