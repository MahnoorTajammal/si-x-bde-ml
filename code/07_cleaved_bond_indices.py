"""Identify WHICH Si-X bond was cleaved in each DFT calculation, then recompute the bond-dependent descriptors on that pair.
(Reviewer 2, comment 4.)

Idea: for every Si-X bond of the labelled type in the SMILES graph (hydrogens explicit), cut it and compare the two resulting
fragments (element-labelled graphs) with the optimised frag1 / frag2 geometries of the Gaussian job (graphs built from
covalent radii). The cut whose fragments are isomorphic to the DFT fragments is the cleaved bond.

Usage   python 07_cleaved_bond_indices.py  <training_or_test.csv>  <logs_dir>  <out.csv>
        logs_dir/<compound_id>/{frag1,frag2}.log   (or .xyz)   -- adapt PATTERN below to your folder names
        python 07_cleaved_bond_indices.py --selftest           (synthetic check, no logs needed)
Output columns: si_idx, x_idx (RDKit indices in Chem.AddHs(MolFromSmiles(SMILES))), n_matching_sites, charges_consistent,
                QC_si_gasteiger_charge, QC_x_gasteiger_charge, QC_bond_polarity_index   (recomputed on the cleaved pair)
"""
import sys, re, numpy as np, pandas as pd, networkx as nx
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem import rdPartialCharges
RDLogger.DisableLog("rdApp.*")
PT = Chem.GetPeriodicTable()
PATTERN = "{id}/{frag}.log"          # <-- adapt: e.g. "{id}/{frag}.xyz"

def read_geometry(path):
    """Last 'Standard orientation' (or 'Input orientation') block of a Gaussian log, or a plain .xyz file."""
    p = Path(path); t = p.read_text(errors="ignore")
    if p.suffix == ".xyz":
        L = t.strip().splitlines()[2:]; return [(PT.GetElementSymbol(int(PT.GetAtomicNumber(l.split()[0]))) if False else l.split()[0],
                                                np.array(l.split()[1:4], float)) for l in L]
    key = "Standard orientation:" if "Standard orientation:" in t else "Input orientation:"
    blk = t.split(key)[-1].splitlines()[5:]; atoms = []
    for l in blk:
        if l.strip().startswith("---"): break
        f = l.split(); atoms.append((PT.GetElementSymbol(int(f[1])), np.array(f[3:6], float)))
    return atoms

def geom_graph(atoms, scale=1.25):
    G = nx.Graph()
    for i, (s, _) in enumerate(atoms): G.add_node(i, el=s)
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            d = np.linalg.norm(atoms[i][1] - atoms[j][1])
            if d < scale * (PT.GetRcovalent(atoms[i][0]) + PT.GetRcovalent(atoms[j][0])): G.add_edge(i, j)
    return G

def mol_graph(mol):
    G = nx.Graph()
    for a in mol.GetAtoms(): G.add_node(a.GetIdx(), el=a.GetSymbol())
    for b in mol.GetBonds(): G.add_edge(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
    return G

same = lambda A, B: nx.is_isomorphic(A, B, node_match=lambda a, b: a["el"] == b["el"])

def find_cleaved(smiles, bond_type, frag1, frag2):
    """frag1/frag2: lists of (element, xyz). Returns list of (si_idx, x_idx) whose cut reproduces the DFT fragments."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles)); x = bond_type.split("-")[1]; G = mol_graph(mol)
    F1, F2 = geom_graph(frag1), geom_graph(frag2); hits = []
    for b in mol.GetBonds():
        a, c = b.GetBeginAtom(), b.GetEndAtom()
        for si, o in ((a, c), (c, a)):
            if si.GetSymbol() == "Si" and o.GetSymbol() == x:
                H = G.copy(); H.remove_edge(si.GetIdx(), o.GetIdx())
                comps = list(nx.connected_components(H))
                if len(comps) != 2: continue            # ring: not a simple homolysis
                S = [H.subgraph(cc).copy() for cc in comps]
                if (same(S[0], F1) and same(S[1], F2)) or (same(S[0], F2) and same(S[1], F1)):
                    hits.append((si.GetIdx(), o.GetIdx()))
                    if x == "Si": hits.append((o.GetIdx(), si.GetIdx()))   # symmetric label; keep both orientations
    return mol, sorted(set(hits))

def pair_descriptors(mol, si_i, x_i):
    m = Chem.Mol(mol); rdPartialCharges.ComputeGasteigerCharges(m)
    q = [a.GetDoubleProp("_GasteigerCharge") for a in m.GetAtoms()]; q = [c if np.isfinite(c) else 0.0 for c in q]
    qs, qx = q[si_i], q[x_i]
    return qs, qx, abs(qs - qx) / (abs(qs) + abs(qx) + 1e-9)       # same formula as the original notebook

def run(csv, logs, out):
    df = pd.read_csv(csv); rows = []
    for _, r in df.iterrows():
        try:
            f1 = read_geometry(Path(logs) / PATTERN.format(id=r.compound_id, frag="frag1"))
            f2 = read_geometry(Path(logs) / PATTERN.format(id=r.compound_id, frag="frag2"))
            mol, hits = find_cleaved(r.SMILES, r.bond_type, f1, f2)
            if not hits: rows.append(dict(compound_id=r.compound_id, n_matching_sites=0)); continue
            ch = [pair_descriptors(mol, s, x) for s, x in hits]
            rows.append(dict(compound_id=r.compound_id, si_idx=hits[0][0], x_idx=hits[0][1], n_matching_sites=len(hits),
                             charges_consistent=bool(np.allclose([c[0] for c in ch], ch[0][0], atol=1e-3) and np.allclose([c[1] for c in ch], ch[0][1], atol=1e-3)),
                             QC_si_gasteiger_charge=ch[0][0], QC_x_gasteiger_charge=ch[0][1], QC_bond_polarity_index=ch[0][2]))
        except Exception as e: rows.append(dict(compound_id=r.compound_id, n_matching_sites=-1, error=str(e)[:80]))
    o = pd.DataFrame(rows); o.to_csv(out, index=False)
    print("assigned:", int((o.n_matching_sites > 0).sum()), "| no match:", int((o.n_matching_sites == 0).sum()), "| errors:", int((o.n_matching_sites < 0).sum()))
    print("compounds with >1 matching site:", int((o.n_matching_sites > 1).sum()), "| of which charges differ:", int((o.get("charges_consistent", True) == False).sum()))

def selftest():
    from rdkit.Chem import AllChem
    ok = 0; cases = [("CCN[SiH](CS)CS", "Si-C"), ("CCCC[Si](O)(OC(C)C)OC(C)C", "Si-O"), ("C=C[Si](F)([SiH3])Br", "Si-Si"), ("C[Si](C)(C)[SiH3]", "Si-H")]
    for smi, bt in cases:
        mol = Chem.AddHs(Chem.MolFromSmiles(smi)); AllChem.EmbedMolecule(mol, randomSeed=7); conf = mol.GetConformer(); x = bt.split("-")[1]
        cands = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) if b.GetBeginAtom().GetSymbol() == "Si" else (b.GetEndAtomIdx(), b.GetBeginAtomIdx())
                 for b in mol.GetBonds() if {b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol()} == ({"Si", x} if x != "Si" else {"Si"})]
        si, xi = cands[-1]; H = mol_graph(mol); H.remove_edge(si, xi); comps = list(nx.connected_components(H))
        frag = lambda cc: [(mol.GetAtomWithIdx(i).GetSymbol(), np.array(conf.GetAtomPosition(i))) for i in sorted(cc)]
        _, hits = find_cleaved(smi, bt, frag(comps[0]), frag(comps[1]))
        good = (si, xi) in hits; ok += good
        print(f"{smi:32s}{bt:6s} true cut {(si, xi)}  found {hits}  {'OK' if good else 'FAIL'}")
    print(f"{ok}/{len(cases)} passed")

if __name__ == "__main__":
    selftest() if sys.argv[1] == "--selftest" else run(*sys.argv[1:4])
