"""Recompute 298 K BDE(H) and BDE(E0) from EXISTING Gaussian freq outputs (Reviewer 1, concern 1).
Expects  logs/<compound_id>/{parent,frag1,frag2}.log  -- adapt the path pattern to your folders.
Hartree -> kcal/mol: 627.5095.  Radical fragments: use the 'Sum of electronic and thermal Enthalpies' line."""
import re, sys, pandas as pd
from pathlib import Path
H2KCAL = 627.5095
def grab(path):
    t = Path(path).read_text(errors="ignore")
    f = lambda pat: float(re.findall(pat, t)[-1])
    return dict(E=f(r"SCF Done:.*?=\s+(-?\d+\.\d+)"), ZPE=f(r"Zero-point correction=\s+(-?\d+\.\d+)"),
                H=f(r"Sum of electronic and thermal Enthalpies=\s+(-?\d+\.\d+)"), nimag=len(re.findall(r"imaginary frequencies", t)))
rows = []
for d in sorted(Path(sys.argv[1]).iterdir()):
    try:
        P, A, B = (grab(d / f"{n}.log") for n in ("parent", "frag1", "frag2"))
        rows.append(dict(compound_id=d.name, BDE_E=(A["E"] + B["E"] - P["E"]) * H2KCAL,
                         BDE_E0=(A["E"] + A["ZPE"] + B["E"] + B["ZPE"] - P["E"] - P["ZPE"]) * H2KCAL,
                         BDE_H298=(A["H"] + B["H"] - P["H"]) * H2KCAL))
    except Exception as e: print("skip", d.name, e)
out = pd.DataFrame(rows); out["dH_minus_E"] = out.BDE_H298 - out.BDE_E
out.to_csv("bde_enthalpy_recomputed.csv", index=False); print(out.describe().round(2))
