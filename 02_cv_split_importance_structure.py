"""Repeated CV, substituent/cluster split, within-class (delta) learning, permutation importance, structural checks.
Reviewer 1 (variability, scaffold/substituent split) ; Reviewer 2 comments 1b, 2, 3, 4, 5, 6c, 7a."""
import numpy as np, pandas as pd
from sklearn.model_selection import RepeatedKFold, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from common import *
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdPartialCharges
from rdkit.ML.Cluster import Butina
RDLogger.DisableLog("rdApp.*")

tr, te, feats = load()
full = pd.concat([tr, te], ignore_index=True)
feats_noid = [f for f in feats if f not in IDENTITY]
rows = []

def cv_eval(df, splits, label, models=("RF", "XGBoost", "GPR")):
    out = []
    for k, (a, b) in enumerate(splits):
        A, Bt = df.iloc[a], df.iloc[b]
        cm = class_mean_predict(A, Bt)
        r = {"fold": k, "Class-mean": metrics(Bt.BDE_kcal_mol.values, cm)["RMSE"]}
        for n in models:
            p = fit_predict(n, A[feats].values, A.BDE_kcal_mol.values, Bt[feats].values)
            r[n] = metrics(Bt.BDE_kcal_mol.values, p)["RMSE"]
            # within-class skill relative to class mean
            r[n + "_skill"] = 1 - ((Bt.BDE_kcal_mol.values - p) ** 2).sum() / ((Bt.BDE_kcal_mol.values - cm) ** 2).sum()
        out.append(r)
    o = pd.DataFrame(out); o.insert(0, "protocol", label)
    return o

# 1. repeated 5x3 CV on the 1,000 training compounds (random split)
rkf = list(RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEED).split(tr))
r1 = cv_eval(tr.reset_index(drop=True), rkf, "random 5x3 repeated CV")

# 2. substituent/structure-cluster split: Butina clustering of Morgan FPs (Tanimoto distance 0.6), GroupKFold
def fps(smiles):
    return [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048) for s in smiles]
fp = fps(tr.SMILES)
dist = []
for i in range(1, len(fp)):
    dist.extend(1 - np.array(DataStructs.BulkTanimotoSimilarity(fp[i], fp[:i])))
cl = Butina.ClusterData(dist, len(fp), 0.6, isDistData=True)
groups = np.zeros(len(fp), int)
for gi, c in enumerate(cl):
    for m in c: groups[m] = gi
print("Butina clusters:", len(cl), " largest:", max(len(c) for c in cl))
gkf = list(GroupKFold(5).split(tr, groups=groups))
r2 = cv_eval(tr.reset_index(drop=True), gkf, "cluster-held-out (GroupKFold, Butina 0.6)")

# 3. leave-one-substituent-motif-out style check: hold out all Si(OH)3-containing compounds
mol_sioh3 = tr.SMILES.apply(lambda s: Chem.MolFromSmiles(s).HasSubstructMatch(Chem.MolFromSmarts("[Si]([OX2H])([OX2H])[OX2H]")))
print("Si(OH)3-containing in train:", int(mol_sioh3.sum()), "test:", int(te.SMILES.apply(lambda s: Chem.MolFromSmiles(s).HasSubstructMatch(Chem.MolFromSmarts("[Si]([OX2H])([OX2H])[OX2H]"))).sum()))
res = pd.concat([r1, r2]); res.to_csv(RES / "repeated_and_cluster_cv.csv", index=False)
summ = res.groupby("protocol").agg(["mean", "std"]).round(3)
print(summ.T.to_string()); summ.to_csv(RES / "repeated_and_cluster_cv_summary.csv")

# 4. does the model learn anything beyond identity?  (a) no identity descriptors, (b) delta-learning on class-mean residual
ytr, yte = tr.BDE_kcal_mol.values, te.BDE_kcal_mol.values
out = []
for n in ["RF", "XGBoost"]:
    p_all = fit_predict(n, tr[feats].values, ytr, te[feats].values)
    p_noid = fit_predict(n, tr[feats_noid].values, ytr, te[feats_noid].values)
    cm_tr = tr.bond_type.map(tr.groupby("bond_type").BDE_kcal_mol.mean()).values
    cm_te = class_mean_predict(tr, te)
    p_delta = cm_te + fit_predict(n, tr[feats_noid].values, ytr - cm_tr, te[feats_noid].values)
    for lab, p in [("17 descriptors", p_all), ("15 descriptors (no identity constants)", p_noid), ("class mean + model on 15 desc. (delta)", p_delta)]:
        out.append(dict(model=n, setting=lab, **metrics(yte, p), within_class_skill=1 - ((yte - p) ** 2).sum() / ((yte - cm_te) ** 2).sum()))
ab = pd.DataFrame(out); ab.to_csv(RES / "identity_ablation.csv", index=False); print(ab.round(3).to_string(index=False))

# 5. permutation importance on the held-out test set (RF, n_repeats=30) ; RMSE increase
sc = StandardScaler().fit(tr[feats].values)
rf = make_models()["RF"]().fit(sc.transform(tr[feats].values), ytr)
pi = permutation_importance(rf, sc.transform(te[feats].values), yte, n_repeats=30, random_state=SEED,
                            scoring="neg_root_mean_squared_error")
pimp = pd.DataFrame({"feature": feats, "dRMSE_mean": pi.importances_mean, "dRMSE_sd": pi.importances_std,
                     "MDI": rf.feature_importances_}).sort_values("dRMSE_mean", ascending=False)
pimp.to_csv(RES / "rf_permutation_importance_test.csv", index=False); print(pimp.round(3).to_string(index=False))

# 6. structural checks on the 1,200 molecules (Reviewer 2, comments 3-5)
def stats_row(r):
    m = Chem.MolFromSmiles(r.SMILES); x = r.bond_type.split("-")[1]
    si = [a for a in m.GetAtoms() if a.GetSymbol() == "Si"]
    n_xbonds = sum(1 for a in si for nb in a.GetNeighbors() if nb.GetSymbol() == x)
    # Gasteiger recomputation and comparison to the stored "QC" columns
    mh = Chem.AddHs(m); rdPartialCharges.ComputeGasteigerCharges(m)
    q = [a.GetDoubleProp("_GasteigerCharge") for a in m.GetAtoms()]
    return pd.Series(dict(n_Si=len(si), n_SiX_bonds=n_xbonds, gap_recalc=abs(max(q) - min(q)),
                          has_C=any(a.GetSymbol() == "C" for a in m.GetAtoms()),
                          siloxane=m.HasSubstructMatch(Chem.MolFromSmarts("[Si]O[Si]")),
                          ring=m.GetRingInfo().NumRings() > 0 and any(a.GetSymbol() == "Si" and a.IsInRing() for a in m.GetAtoms()),
                          SiOH3=m.HasSubstructMatch(Chem.MolFromSmarts("[Si]([OX2H])([OX2H])[OX2H]"))))
sr = full.apply(stats_row, axis=1)
print("multi-Si:", int((sr.n_Si > 1).sum()), "| >1 Si-X bond of labelled type (explicit Si-H not counted):", int((sr.n_SiX_bonds > 1).sum()),
      "| no carbon:", int((~sr.has_C).sum()), "| siloxane Si-O-Si:", int(sr.siloxane.sum()), "| Si-containing ring:", int(sr.ring.sum()),
      "| Si(OH)3:", int(sr.SiOH3.sum()))
print("corr(QC_homo_lumo_gap, |max q - min q|) =", round(np.corrcoef(full.QC_homo_lumo_gap, sr.gap_recalc)[0, 1], 4),
      "| max abs diff =", float(np.abs(full.QC_homo_lumo_gap - sr.gap_recalc).max()))
print("QC_bond_polarity_index >= 0.99:", round((tr.QC_bond_polarity_index >= .99).mean(), 3), "(train)")
sr.assign(compound_id=full.compound_id).to_csv(RES / "structural_checks.csv", index=False)
