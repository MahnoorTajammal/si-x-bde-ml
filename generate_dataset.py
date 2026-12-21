#!/usr/bin/env python3
"""
Silicon Covalent Compound SMILES Generator

Generates 1200 unique silicon covalent compounds as SMILES strings.
Silicon is TETRAVALENT (4 bonds), unlike aluminium (3 bonds).

Output:
  - silicon_covalent_1200.csv
"""

from rdkit import Chem
import itertools
import random
import pandas as pd

# Set seed for reproducibility
random.seed(42)

# --- Define substituents for each bond type ---
# Silicon is tetravalent: Si forms 4 bonds
subs = {
    "H":  ["[H]"],
    "C":  ["C", "CC", "CCC", "CCCC", "c1ccccc1", "CC(C)C", "C=C"],
    "O":  ["O", "OC", "OCC", "OC(C)C", "Oc1ccccc1"],
    "N":  ["N", "NC", "CN", "NCC", "N(C)C"],
    "S":  ["S", "SC", "CS", "SCC"],
    "F":  ["F"],
    "Cl": ["Cl"],
    "Br": ["Br"],
    "I":  ["I"],
    # Silicon-compatible ligands (tetravalent Si)
    "Si": ["[SiH3]", "[Si](C)(C)C", "[Si](O)(O)O"],
}

elements = list(subs.keys())


def build_si_smiles(groups):
    """
    Build SMILES for a tetravalent silicon center.
    Silicon has 4 bonds, so always combine exactly 4 substituents.
    """
    return "[Si]" + "".join(f"({g})" for g in groups[:-1]) + groups[-1]


# --- Generate molecules ---
all_smiles = set()

# Silicon is tetravalent → combinations of 4 substituents
combos = list(itertools.combinations_with_replacement(elements, 4))
random.shuffle(combos)

print("Generating silicon covalent compounds...")

for combo in combos:
    for _ in range(30):   # multiple random variants per element combination
        chosen = [random.choice(subs[t]) for t in combo]
        smi = build_si_smiles(chosen)

        mol = Chem.MolFromSmiles(smi)
        if mol:
            can = Chem.MolToSmiles(mol)
            if "Si" in can:
                all_smiles.add(can)

    if len(all_smiles) > 0 and len(all_smiles) % 100 == 0:
        print(f"  Progress: {len(all_smiles)} valid Si molecules...")

    if len(all_smiles) >= 1200:
        break

# Fallback: if not enough from combinations, brute-force single-element repeats
if len(all_smiles) < 1200:
    print(f"  Supplementing... currently {len(all_smiles)}")
    fallback_combos = list(itertools.combinations_with_replacement(elements, 4))
    for combo in fallback_combos:
        for _ in range(50):
            chosen = [random.choice(subs[t]) for t in combo]
            smi = build_si_smiles(chosen)
            mol = Chem.MolFromSmiles(smi)
            if mol:
                can = Chem.MolToSmiles(mol)
                if "Si" in can:
                    all_smiles.add(can)
        if len(all_smiles) >= 1200:
            break

# --- Save results ---
smiles_list = sorted(list(all_smiles))[:1200]

print(f"\n✅ Generated {len(smiles_list)} silicon covalent compounds.")

df = pd.DataFrame(smiles_list, columns=["SMILES"])
df.to_csv("silicon_covalent_1200.csv", index=False)

print("💾 Saved dataset to silicon_covalent_1200.csv")
print(df.head(15))
