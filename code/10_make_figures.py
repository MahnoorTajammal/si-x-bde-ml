"""All revision figures from results/ (classical + Deep NN + GNN if their prediction files exist). Output: results/figs/*.png"""
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, seaborn as sns
from common import *
FIG = RES / "figs"; FIG.mkdir(exist_ok=True)
COL = {"Si-C":"#E63946","Si-N":"#2196F3","Si-O":"#FF9800","Si-F":"#4CAF50","Si-H":"#9C27B0","Si-S":"#00BCD4","Si-Cl":"#FF5722","Si-Br":"#795548","Si-I":"#607D8B","Si-Si":"#F06292"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
DISP = {"QC_homo_lumo_gap": "QC_charge_range", "QC_electrophilicity": "QC_electrophilicity_proxy"}   # honest names (Gasteiger-based, not DFT)
LAB = {"Deep NN": "Deep NN (10-seed avg.)", "GNN": "GNN (5-seed avg.)"}
P = pd.read_csv(RES / "test_predictions.csv"); y = P.y.values; bt = P.bond_type.values
for nm, f in [("Deep NN", "deepnn_test_pred_mean.npy"), ("GNN", "gnn_test_pred_mean.npy")]:
    if (RES / f).exists(): P[nm] = np.load(RES / f)
    else: print("missing", f, "-> skipped", nm)
models = [m for m in ["Class-mean baseline", "RF", "XGBoost", "GPR", "MLP", "SVR", "Deep NN", "GNN"] if m in P]
# 1 parity plots
n = len(models); c = 4; r = int(np.ceil(n / c)); fig, ax = plt.subplots(r, c, figsize=(4.2 * c, 4 * r)); ax = np.atleast_1d(ax).ravel()
for a, m in zip(ax, models):
    for b in BOND_TYPES: k = bt == b; a.scatter(y[k], P[m][k], s=14, c=COL[b], linewidths=0, alpha=.85)
    lo, hi = y.min() - 3, y.max() + 3; a.plot([lo, hi], [lo, hi], "k--", lw=1); a.set_xlim(lo, hi); a.set_ylim(lo, hi)
    mt = metrics(y, P[m].values); a.set_title(LAB.get(m, m), fontweight="bold", fontsize=10); a.text(.04, .94, f"R²={mt['R2']:.3f}\nRMSE={mt['RMSE']:.2f}\nMAE={mt['MAE']:.2f}", transform=a.transAxes, va="top", fontsize=8)
    a.set_xlabel("Actual BDE (kcal/mol)"); a.set_ylabel("Predicted")
for a in ax[n:]: a.axis("off")
fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=COL[b], label=b) for b in BOND_TYPES], ncol=10, frameon=False, loc="lower center", bbox_to_anchor=(.5, -.02))
plt.tight_layout(rect=(0, .04, 1, 1)); plt.savefig(FIG / "fig_parity_all_models.png"); plt.close()
# 2 RMSE with bootstrap CI
rng = np.random.default_rng(SEED); idx = rng.integers(0, len(y), (2000, len(y))); rows = []
for m in models:
    p = P[m].values; rm = np.sqrt(((y[idx] - p[idx]) ** 2).mean(1)); rows.append((m, metrics(y, p)["RMSE"], *np.percentile(rm, [2.5, 97.5])))
d = pd.DataFrame(rows, columns=["model", "RMSE", "lo", "hi"]); d.to_csv(RES / "all_models_rmse_ci.csv", index=False); d["model"] = d.model.map(lambda x: LAB.get(x, x))
fig, a = plt.subplots(figsize=(7.5, 4)); a.barh(d.model, d.RMSE, xerr=[d.RMSE - d.lo, d.hi - d.RMSE], color="#2196F3", capsize=3)
a.axvline(d.RMSE[0], c="k", ls=":", lw=1); a.set_xlabel("External-test RMSE, 95% bootstrap CI (kcal/mol)"); a.invert_yaxis()
plt.tight_layout(); plt.savefig(FIG / "fig_rmse_ci_all_models.png"); plt.close()
# 3 per-class RMSE and within-class R2 heat maps
for key, fn, cm, ttl in [("RMSE", lambda yy, pp: np.sqrt(np.mean((yy - pp) ** 2)), "viridis_r", "Per-class RMSE (kcal/mol)"),
                         ("R2", lambda yy, pp: 1 - ((yy - pp) ** 2).sum() / ((yy - yy.mean()) ** 2).sum(), "RdYlGn", "Within-class R²")]:
    M = pd.DataFrame({m: [fn(y[bt == b], P[m].values[bt == b]) for b in BOND_TYPES] for m in models}, index=BOND_TYPES)
    M.to_csv(RES / f"per_class_{key}_all_models.csv"); fig, a = plt.subplots(figsize=(9, 5))
    M = M.rename(columns=LAB); kw = dict(vmin=-0.5, vmax=1.0) if key == "R2" else {}
    sns.heatmap(M, annot=True, fmt=".2f", cmap=cm, ax=a, cbar_kws={"shrink": .8}, **kw); a.set_title(ttl + (" (colour scale clipped at \u22120.5)" if key == "R2" else ""), fontweight="bold", fontsize=10)
    a.set_yticklabels(a.get_yticklabels(), rotation=0); a.set_xticklabels(a.get_xticklabels(), rotation=35, ha="right")
    plt.tight_layout(); plt.savefig(FIG / f"fig_per_class_{key}.png"); plt.close()
# 4 permutation importance (RF test; Deep NN if available)
pi = pd.read_csv(RES / "rf_permutation_importance_test.csv").sort_values("dRMSE_mean"); pi["feature"] = pi.feature.replace(DISP); fig, a = plt.subplots(figsize=(7, 5))
a.barh(pi.feature, pi.dRMSE_mean, xerr=pi.dRMSE_sd, color=["#E63946" if f in IDENTITY else "#2196F3" for f in pi.feature])
a.set_xlabel("Increase in test RMSE when permuted (kcal/mol)"); a.set_title("RF permutation importance (red = bond-identity constants)", fontsize=10)
plt.tight_layout(); plt.savefig(FIG / "fig_permutation_importance_RF.png"); plt.close()
if (RES / "deepnn_permutation_importance.csv").exists():
    pd_ = pd.read_csv(RES / "deepnn_permutation_importance.csv").sort_values("dRMSE_mean"); pd_["feature"] = pd_.feature.replace(DISP); fig, a = plt.subplots(figsize=(7, 5))
    a.barh(pd_.feature, pd_.dRMSE_mean, xerr=pd_.dRMSE_sd, color=["#E63946" if f in IDENTITY else "#FF9800" for f in pd_.feature]); a.set_xlabel("Increase in test RMSE when permuted (kcal/mol)"); a.set_title("Deep NN permutation importance (red = bond-identity constants)", fontsize=10)
    plt.tight_layout(); plt.savefig(FIG / "fig_permutation_importance_DeepNN.png"); plt.close()
# 5 repeated-CV comparison
cv = pd.read_csv(RES / "repeated_and_cluster_cv.csv"); fig, a = plt.subplots(figsize=(8, 4))
g = cv.groupby("protocol")[["Class-mean", "RF", "XGBoost", "GPR"]].agg(["mean", "std"]); w = .2
for i, m in enumerate(["Class-mean", "RF", "XGBoost", "GPR"]):
    a.bar(np.arange(len(g)) + i * w, g[(m, "mean")], w, yerr=g[(m, "std")], label=m, capsize=2)
a.set_xticks(np.arange(len(g)) + 1.5 * w); a.set_xticklabels(["Structure-cluster held-out CV" if s.startswith("cluster") else "Random 5\u00d73 repeated CV" for s in g.index]); a.set_ylabel("CV RMSE (kcal/mol)"); a.legend(frameon=False)
plt.tight_layout(); plt.savefig(FIG / "fig_random_vs_cluster_cv.png"); plt.close()
print("saved:", sorted(p.name for p in FIG.glob("*.png")))
