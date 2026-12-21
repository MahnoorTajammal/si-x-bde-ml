"""Residual / outlier analysis of the Deep NN (average of the 10 seeds) and RF on the external test set -> results/figs/fig_residuals_*.png, results/outliers_deepnn.csv
(replaces Figures 8-10 of the old notebook; needs no torch -- uses results/deepnn_test_pred_mean.npy)."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from common import *
FIG = RES / "figs"; FIG.mkdir(exist_ok=True)
COL = {"Si-C":"#E63946","Si-N":"#2196F3","Si-O":"#FF9800","Si-F":"#4CAF50","Si-H":"#9C27B0","Si-S":"#00BCD4","Si-Cl":"#FF5722","Si-Br":"#795548","Si-I":"#607D8B","Si-Si":"#F06292"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
tr, te, feats = load(); P = pd.read_csv(RES / "test_predictions.csv"); y = te.BDE_kcal_mol.values
pred = np.load(RES / "deepnn_test_pred_mean.npy"); res = y - pred; z = (res - res.mean()) / res.std(); out = np.abs(z) > 2
k = int(out.sum()); pexp = 2 * (1 - stats.norm.cdf(2))
print(f"Deep NN (10-seed average): mean residual {res.mean():.2f}, SD {res.std():.2f}, |z|>2: {k} ({k/2:.1f}%); expected {200*pexp:.1f}; P(>= {k}) = {1-stats.binom.cdf(k-1,200,pexp):.2f}")
print("Shapiro-Wilk p =", round(stats.shapiro(res).pvalue, 3)); print("outliers by class:", te.bond_type[out].value_counts().to_dict())
o = te.assign(pred=pred, residual=res, z=z)[out][["compound_id", "SMILES", "bond_type", "BDE_kcal_mol", "pred", "residual", "z"]].sort_values("z", key=abs, ascending=False)
o.to_csv(RES / "outliers_deepnn.csv", index=False); print(o.round(2).to_string(index=False))
print("class SD (train):", tr.groupby("bond_type").BDE_kcal_mol.std().round(1).to_dict()); print("mean residual by class:", pd.Series(res).groupby(te.bond_type.values).mean().round(2).to_dict())
# Fig 8: residual plots
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
for b in BOND_TYPES: k_ = (te.bond_type == b).values; ax[0].scatter(pred[k_], res[k_], s=16, c=COL[b], label=b, linewidths=0)
ax[0].axhline(0, c="k", ls="--", lw=1); ax[0].set_xlabel("Predicted BDE (kcal/mol)"); ax[0].set_ylabel("Residual (actual − predicted)"); ax[0].set_title("A  Residuals vs prediction", loc="left", fontweight="bold"); ax[0].legend(ncol=2, fontsize=7, frameon=False)
order = [b for b in BOND_TYPES]; ax[1].axvline(0, c="k", lw=.8)
for i, b in enumerate(order):
    r = res[(te.bond_type == b).values]; ax[1].scatter(r, np.full(len(r), i) + np.random.default_rng(0).uniform(-.12, .12, len(r)), s=10, c=COL[b], linewidths=0); ax[1].plot([r.mean()], [i], "k|", ms=12)
ax[1].set_yticks(range(len(order))); ax[1].set_yticklabels(order); ax[1].set_xlabel("Residual (kcal/mol)"); ax[1].set_title("B  Residuals per bond class (| = mean)", loc="left", fontweight="bold")
sns.boxplot(x=te.bond_type.values, y=res, order=order, palette=COL, showfliers=False, ax=ax[2]); ax[2].axhline(0, c="k", ls="--", lw=1); ax[2].tick_params(axis="x", rotation=45); ax[2].set_ylabel("Residual (kcal/mol)"); ax[2].set_title("C  Box plots (outliers hidden)", loc="left", fontweight="bold")
plt.tight_layout(); plt.savefig(FIG / "fig_residuals_overview.png"); plt.close()
# Fig 9: standardized residuals + UMAP
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6)); ax[0].scatter(range(200), z, s=14, c=[COL[b] for b in te.bond_type], linewidths=0)
ax[0].scatter(np.where(out)[0], z[out], s=70, facecolors="none", edgecolors="red"); [ax[0].axhline(v, c="k", ls="--", lw=.8) for v in (-2, 2)]
ax[0].set_xlabel("Test sample index"); ax[0].set_ylabel("Standardized residual z"); ax[0].set_title(f"A  {k} outliers with |z| > 2 (Deep NN, 10-seed average)", loc="left", fontweight="bold", fontsize=10)
try:
    import umap; from sklearn.preprocessing import StandardScaler
    emb = umap.UMAP(random_state=SEED, n_neighbors=15, min_dist=.1).fit_transform(StandardScaler().fit(tr[feats]).transform(te[feats]))
    for b in BOND_TYPES: k_ = (te.bond_type == b).values; ax[1].scatter(emb[k_, 0], emb[k_, 1], s=16, c=COL[b], linewidths=0)
    ax[1].scatter(emb[out, 0], emb[out, 1], s=80, facecolors="none", edgecolors="red"); ax[1].set_xlabel("UMAP 1"); ax[1].set_ylabel("UMAP 2"); ax[1].set_title("B  Outliers on the UMAP of the test set", loc="left", fontweight="bold")
except Exception as e: ax[1].axis("off"); print("UMAP skipped:", e, "(pip install umap-learn)")
plt.tight_layout(); plt.savefig(FIG / "fig_outliers.png"); plt.close(); print("saved figures")
