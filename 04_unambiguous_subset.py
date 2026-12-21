"""Sensitivity analysis: performance on test compounds whose labelled bond type occurs exactly once (single Si, single Si-X site).
Reviewer 2 comment 4."""
import pandas as pd, numpy as np
from common import *
from rdkit import Chem
tr, te, feats = load()
sc = pd.read_csv(RES / "structural_checks.csv")
full = pd.concat([tr, te], ignore_index=True); full["n_SiX"] = sc.n_SiX_bonds.values; full["n_Si"] = sc.n_Si.values
# Si-H: count explicit [SiH*] hydrogens as sites
def n_sites(r):
    m = Chem.MolFromSmiles(r.SMILES); x = r.bond_type.split("-")[1]
    if x == "H": return sum(a.GetTotalNumHs() for a in m.GetAtoms() if a.GetSymbol() == "Si")
    return r.n_SiX
full["n_sites"] = full.apply(n_sites, axis=1)
te2 = full.iloc[len(tr):].reset_index(drop=True)
p = pd.read_csv(RES / "test_predictions.csv")
rows = []
for lab, mk in [("all test (n=200)", np.ones(200, bool)), ("exactly one labelled-type site (single, unambiguous)", (te2.n_sites == 1).values),
                (">1 labelled-type site (ambiguous)", (te2.n_sites > 1).values)]:
    for mname in ["Class-mean baseline", "RF", "XGBoost"]:
        rows.append(dict(subset=lab, n=int(mk.sum()), model=mname, **metrics(p.y.values[mk], p[mname].values[mk])))
o = pd.DataFrame(rows); o.to_csv(RES / "unambiguous_subset.csv", index=False); print(o.round(3).to_string(index=False))
print("sites per compound across all 1200:", full.n_sites.value_counts().sort_index().to_dict())
