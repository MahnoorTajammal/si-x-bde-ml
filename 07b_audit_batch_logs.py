"""Audit ALL compounds from batched Gaussian logs (one log may contain many compounds: titles compound_XXXX_{frag1,frag2,parent}).
For each compound: (1) recompute D_e = E(frag1)+E(frag2)-E(parent) and compare with the CSV label, (2) check that the parent geometry matches the
SMILES graph, (3) check that the two optimised fragments equal the fragments obtained by cutting a Si-X bond of the labelled type,
(4) report cleaved-bond atom indices and bond-pair descriptors, (5) flag imaginary frequencies and large <S**2>.
usage:  python 07b_audit_batch_logs.py  <folder_with_logs_or_one_log>  <out.csv>      (reads ../data/*.csv)
Rows with fragments_match_cut == False are SUSPECT LABELS (e.g. compound_0338: CH3S. computed instead of .CH2SH)."""
import re, sys, glob, numpy as np, pandas as pd, importlib.util
from pathlib import Path
here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("m07", here / "07_cleaved_bond_indices.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
H2K = 627.5095
def parse(path, jobs):
    for p in re.split(r"(?= Entering Link 1 = )", Path(path).read_text(errors="ignore")):
        t = re.search(r"compound_(\d+)_(frag1|frag2|parent)", p)
        if not t or "Standard orientation:" not in p: continue
        blk = p.split("Standard orientation:")[-1].splitlines()[5:]; at = []
        for l in blk:
            if l.strip().startswith("---"): break
            f = l.split(); at.append((m.PT.GetElementSymbol(int(f[1])), np.array(f[3:6], float)))
        en = re.findall(r"SCF Done:\s+E\(\S+\)\s+=\s+(-?\d+\.\d+)", p)
        fr = [float(x) for mm in re.findall(r"Frequencies --\s+(.*)", p) for x in mm.split()]
        s2 = re.findall(r"S\*\*2 before annihilation\s+[\d.]+,\s+after\s+([\d.]+)", p)
        jobs[(t.group(1), t.group(2))] = dict(atoms=at, E=float(en[-1]) if en else np.nan, nimag=sum(f < 0 for f in fr),
                                              s2=float(s2[-1]) if s2 else 0.0, ok="Normal termination" in p and "Error termination" not in p)
if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]; jobs = {}
    for f in (sorted(glob.glob(str(Path(src) / "*"))) if Path(src).is_dir() else [src]): parse(f, jobs)
    d = pd.concat([pd.read_csv(here.parent / "data" / "Si-Training-Dataset.csv"), pd.read_csv(here.parent / "data" / "Si-Test-Dataset.csv")]).set_index("compound_id")
    rows = []
    for cid in sorted({k[0] for k in jobs}):
        c = "compound_" + cid
        if c not in d.index or not all((cid, x) in jobs for x in ("frag1", "frag2", "parent")):
            rows.append(dict(compound_id=c, note="missing job(s) or not in CSV")); continue
        r = d.loc[c]; J = {x: jobs[(cid, x)] for x in ("frag1", "frag2", "parent")}
        mol, hits = m.find_cleaved(r.SMILES, r.bond_type, J["frag1"]["atoms"], J["frag2"]["atoms"])
        bde = (J["frag1"]["E"] + J["frag2"]["E"] - J["parent"]["E"]) * H2K
        row = dict(compound_id=c, SMILES=r.SMILES, bond_type=r.bond_type, label=r.BDE_kcal_mol, recomputed=bde, diff=bde - r.BDE_kcal_mol,
                   parent_matches_SMILES=m.same(m.geom_graph(J["parent"]["atoms"]), m.mol_graph(mol)), fragments_match_cut=bool(hits), n_matching_sites=len(hits),
                   max_nimag=max(j["nimag"] for j in J.values()), max_S2_after=max(j["s2"] for j in J.values()), all_terminated_normally=all(j["ok"] for j in J.values()),
                   frag_is_CH3S_radical=(r.bond_type == "Si-C" and any(abs(J[x]["E"] + 49.9212433588) < 2e-5 for x in ("frag1", "frag2"))))   # Si-C labels only: a CH3S. fragment is the CORRECT product for Si-S labels but wrong for Si-C (.CH2SH expected)
        if hits:
            qs, qx, pol = m.pair_descriptors(mol, *hits[0]); row.update(si_idx=hits[0][0], x_idx=hits[0][1], QC_si_gasteiger_charge=qs, QC_x_gasteiger_charge=qx, QC_bond_polarity_index=pol)
        rows.append(row)
    o = pd.DataFrame(rows); o.to_csv(out, index=False)
    print("compounds audited:", len(o), "| suspect (fragments do not match any cut):", int((o.get("fragments_match_cut") == False).sum()),
          "| |recomputed-label|>0.05:", int((o["diff"].abs() > 0.05).sum()), "| imaginary freqs:", int((o.max_nimag > 0).sum()), "| CH3S. fragments (wrong isomer for CH2SH labels):", int((o.get("frag_is_CH3S_radical") == True).sum()))
    print(o[o.fragments_match_cut == False][["compound_id", "SMILES", "label"]].to_string(index=False))
