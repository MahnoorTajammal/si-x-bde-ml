"""PubChem existence check of the generated compounds (as run by the authors, with two safeguards added):
 (1) a hit counts only if a valid CID (> 0) is returned; (2) network/server errors are recorded separately and retried, so they are not
 counted as 'not in PubChem'.   pip install pubchempy tqdm"""
import time, pandas as pd, pubchempy as pcp
from rdkit import Chem
from tqdm import tqdm
CSV_IN, CSV_OUT = "silicon_covalent_1200.csv", "pubchem_lookup_results.csv"
smiles = pd.read_csv(CSV_IN).iloc[:, 0].dropna().unique().tolist(); rows = []
def lookup(can, tries=3):
    for t in range(tries):
        try:
            comps = pcp.get_compounds(can, namespace="smiles"); cids = [c.cid for c in comps if c.cid]
            return (cids[0] if cids else None), "ok"
        except Exception as e: err = str(e)[:60]; time.sleep(2 * (t + 1))
    return None, "error: " + err
for smi in tqdm(smiles, desc="PubChem"):
    mol = Chem.MolFromSmiles(smi)
    if mol is None: rows.append(dict(SMILES=smi, CID=None, In_PubChem=False, status="invalid SMILES")); continue
    cid, status = lookup(Chem.MolToSmiles(mol, isomericSmiles=True)); rows.append(dict(SMILES=smi, CID=cid, In_PubChem=cid is not None, status=status)); time.sleep(0.2)
out = pd.DataFrame(rows); out.to_csv(CSV_OUT, index=False)
print("found:", int(out.In_PubChem.sum()), "| not found:", int(((~out.In_PubChem) & (out.status == "ok")).sum()), "| errors (rerun!):", int(out.status.str.startswith("error").sum()))
