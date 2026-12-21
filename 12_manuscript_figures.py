"""Replacement figures 11-15 of the manuscript in the original style (needs results/ from the Colab run):
fig11_permutation_importance.png, fig12_metrics_heatmap.png, fig13_gnn_external.png, fig14_deepnn_external.png, fig15_models_compared.png"""
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, seaborn as sns
from matplotlib.colors import Normalize
from common import *
FIG = RES / "figs"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
BC = {"Si-C":"#E63946","Si-N":"#2196F3","Si-O":"#FF9800","Si-F":"#4CAF50","Si-H":"#9C27B0","Si-S":"#00BCD4","Si-Cl":"#FF5722","Si-Br":"#795548","Si-I":"#607D8B","Si-Si":"#F06292"}
MC = {"RF":"#E8505B","XGBoost":"#42A5F5","Deep NN":"#FF7043","GPR":"#AB47BC","GNN":"#26C6DA","MLP":"#66BB6A","SVR":"#FFA726","Class mean":"#BDBDBD"}
DISP = {"QC_homo_lumo_gap": "QC_charge_range", "QC_electrophilicity": "QC_electrophilicity_proxy"}
tr, te, feats = load(); y = te.BDE_kcal_mol.values; P = pd.read_csv(RES / "test_predictions.csv")
o = pd.read_csv(RES / "overall_with_bootstrap_ci.csv").set_index("model"); dn = pd.read_csv(RES / "deepnn_seeds_test.csv"); gn = pd.read_csv(RES / "gnn_seeds_test.csv")
cv = pd.read_csv(RES / "repeated_and_cluster_cv.csv"); cv = cv[cv.protocol.str.startswith("random")]; sm = pd.read_csv(RES / "repeated_cv_svr_mlp.csv", index_col=0)
dcv = pd.read_csv(RES / "deepnn_repeated_cv.csv").RMSE; gcv = pd.read_csv(RES / "gnn_cv.csv").RMSE
# ---------- table of values
rows = {}
for m, k in [("RF","RF"),("XGBoost","XGBoost"),("GPR","GPR"),("Class mean","Class-mean")]:
    mo = "Class-mean baseline" if m == "Class mean" else m; r = o.loc[mo]
    rows[m] = dict(R2=r.R2, RMSE=r.RMSE, MAE=r.MAE, CVm=cv[k].mean(), CVs=cv[k].std(), R2e=(r.R2-r.R2_lo, r.R2_hi-r.R2), RMSEe=(r.RMSE-r.RMSE_lo, r.RMSE_hi-r.RMSE), MAEe=(r.MAE-r.MAE_lo, r.MAE_hi-r.MAE))
for m in ["SVR", "MLP"]:
    r = o.loc[m]; rows[m] = dict(R2=r.R2, RMSE=r.RMSE, MAE=r.MAE, CVm=sm.loc[m, "mean"], CVs=sm.loc[m, "sd"], R2e=(r.R2-r.R2_lo, r.R2_hi-r.R2), RMSEe=(r.RMSE-r.RMSE_lo, r.RMSE_hi-r.RMSE), MAEe=(r.MAE-r.MAE_lo, r.MAE_hi-r.MAE))
for m, d, c in [("Deep NN", dn, dcv), ("GNN", gn, gcv)]:
    rows[m] = dict(R2=d.R2.mean(), RMSE=d.RMSE.mean(), MAE=d.MAE.mean(), CVm=c.mean(), CVs=c.std(), R2e=(d.R2.std(),)*2, RMSEe=(d.RMSE.std(),)*2, MAEe=(d.MAE.std(),)*2)
T = pd.DataFrame(rows).T; T.to_csv(RES / "summary_table_values.csv", columns=["R2","RMSE","MAE","CVm","CVs"])
# ---------- Fig 12 heatmap
H = T.drop(index="Class mean")[["R2","RMSE","MAE","CVm","CVs"]].astype(float).sort_values("RMSE")
H = pd.concat([H, T.loc[["Class mean"], ["R2","RMSE","MAE","CVm","CVs"]].astype(float)])
S = H.copy()
for c in S.columns:
    v = H[c].drop("Class mean"); lo, hi = v.min(), v.max(); s = (H[c]-lo)/(hi-lo) if c == "R2" else 1-(H[c]-lo)/(hi-lo); S[c] = s.clip(0, 1)
fig, a = plt.subplots(figsize=(9.5, 5.2)); an = H.copy().round(3).astype(str); an["R2"] = H.R2.map("{:.3f}".format); 
for c in ["RMSE","MAE","CVm","CVs"]: an[c] = H[c].map("{:.2f}".format)
sns.heatmap(S, annot=an, fmt="", cmap="RdYlGn", vmin=0, vmax=1, linewidths=1, linecolor="white", ax=a, cbar_kws={"shrink": .75, "label": "Relative score among the seven models (green = best)"})
a.set_xticklabels(["Test R²", "Test RMSE", "Test MAE", "CV RMSE (mean)", "CV RMSE (std)"], rotation=30, ha="right"); a.set_yticklabels(a.get_yticklabels(), rotation=0)
a.set_title("Model performance summary — external test set (neural networks: mean over seeds)\nCV: repeated 5×3-fold (classical models, Deep NN); 5-fold (GNN)", fontsize=10, fontweight="bold")
plt.savefig(FIG / "fig12_metrics_heatmap.png"); plt.close()
# ---------- Fig 15 bars
order = ["RF","XGBoost","Deep NN","GPR","GNN","MLP","SVR","Class mean"]; fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
for a, (k, t, lo, up) in zip(ax, [("R2","R² (higher = better)",.88,1.0),("RMSE","RMSE, kcal mol⁻¹ (lower = better)",0,None),("MAE","MAE, kcal mol⁻¹ (lower = better)",0,None)]):
    v = [T.loc[m, k] for m in order]; e = np.array([T.loc[m, k+"e"] for m in order], dtype=float).T
    a.bar(order, v, yerr=e, color=[MC[m] for m in order], capsize=3, ecolor="k"); a.set_title(t, fontsize=10, fontweight="bold"); a.tick_params(axis="x", rotation=45)
    for i, val in enumerate(v): a.text(i, val + (0.004 if k == "R2" else 0.12), f"{val:.3f}" if k == "R2" else f"{val:.2f}", ha="center", fontsize=7, fontweight="bold")
    if lo is not None: a.set_ylim(lo, up) if up else a.set_ylim(lo, max(v) * 1.2)
fig.text(.5, -.02, "Error bars: 95% bootstrap CI (classical models, class mean); SD over seeds (Deep NN: 10 seeds, GNN: 5 seeds)", ha="center", fontsize=8, style="italic")
plt.tight_layout(); plt.savefig(FIG / "fig15_models_compared.png"); plt.close()
# ---------- Fig 13 / 14 parity (seed-average predictions)
for nm, f, fn in [("GNN", "gnn_test_pred_mean.npy", "fig13_gnn_external.png"), ("Deep NN", "deepnn_test_pred_mean.npy", "fig14_deepnn_external.png")]:
    p = np.load(RES / f); mt = metrics(y, p); fig, a = plt.subplots(figsize=(9, 5.4))
    for b in BOND_TYPES: k = (te.bond_type == b).values; a.scatter(y[k], p[k], s=26, c=BC[b], label=b, linewidths=0, alpha=.9)
    lo, hi = y.min() - 3, y.max() + 3; a.plot([lo, hi], [lo, hi], "k--", lw=1, alpha=.7); a.set_xlim(lo, hi); a.set_ylim(lo, hi)
    a.set_xlabel("Actual BDE (kcal mol⁻¹)"); a.set_ylabel("Predicted BDE (kcal mol⁻¹)"); a.set_title(f"{nm} — external test set (average of {'5' if nm=='GNN' else '10'} seeds)", fontweight="bold")
    a.text(.03, .96, f"R² = {mt['R2']:.3f}\nRMSE = {mt['RMSE']:.2f}\nMAE = {mt['MAE']:.2f}", transform=a.transAxes, va="top", bbox=dict(fc="white", ec="#ccc", boxstyle="round"))
    a.legend(title="Bond type", bbox_to_anchor=(1.02, .5), loc="center left", frameon=False); plt.savefig(FIG / fn); plt.close(); print(nm, "seed-average:", {k: round(v, 3) for k, v in mt.items()})
# ---------- Fig 11 permutation importance (RF + Deep NN)
CAT = {"EL": "#6ABF69", "QC": "#E8505B", "TP": "#42A5F5", "CO": "#FFA726"}
fig, ax = plt.subplots(1, 2, figsize=(14, 5.6), sharex=False)
for a, (f, t) in zip(ax, [("rf_permutation_importance_test.csv", "RF"), ("deepnn_permutation_importance.csv", "Deep NN")]):
    d = pd.read_csv(RES / f).sort_values("dRMSE_mean"); names = [DISP.get(x, x) for x in d.feature]
    a.barh(names, d.dRMSE_mean, xerr=d.dRMSE_sd, color=[CAT[x[:2]] for x in d.feature], ecolor="k"); a.set_xlabel("Increase in external-test RMSE when permuted (kcal mol⁻¹)"); a.set_title(f"Permutation importance — {t}", fontweight="bold")
ax[1].legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=c) for c in CAT.values()], labels=list(CAT), title="Descriptor group", frameon=False, loc="lower right")
fig.text(.5, -.02, "EL_si_x_radius_sum and EL_x_electronegativity are constant within each bond class (bond-identity descriptors)", ha="center", fontsize=8, style="italic")
plt.tight_layout(); plt.savefig(FIG / "fig11_permutation_importance.png"); plt.close(); print("saved:", sorted(p.name for p in FIG.glob("fig1[1-5]*.png")))
