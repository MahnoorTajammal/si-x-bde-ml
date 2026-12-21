"""Replacement for Figure 3 (training-set parity plots): cross-validated (out-of-fold) predictions + within-class residual-skill panel.
Needs results/cv_oof_RF.csv and cv_oof_XGBoost.csv from 01_baseline_bootstrap_perclass.py."""
import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.patches as mp
from sklearn.metrics import r2_score, mean_squared_error
from common import RES, BOND_TYPES
COL = {"Si-C":"#E63946","Si-N":"#2196F3","Si-O":"#FF9800","Si-F":"#4CAF50","Si-H":"#9C27B0","Si-S":"#00BCD4","Si-Cl":"#FF5722","Si-Br":"#795548","Si-I":"#607D8B","Si-Si":"#F06292"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
fig, ax = plt.subplots(1, 3, figsize=(16, 5))
for a, n in zip(ax[:2], ["RF", "XGBoost"]):
    d = pd.read_csv(RES / f"cv_oof_{n}.csv")
    for b in BOND_TYPES:
        m = d.bond_type == b; a.scatter(d.y[m], d.oof[m], s=14, c=COL[b], alpha=.8, linewidths=0)
    lo, hi = d.y.min() - 3, d.y.max() + 3; a.plot([lo, hi], [lo, hi], "k--", lw=1); a.set_xlim(lo, hi); a.set_ylim(lo, hi)
    a.set_xlabel("Actual BDE (kcal mol$^{-1}$)"); a.set_ylabel("5-fold CV prediction (kcal mol$^{-1}$)")
    a.set_title(f"{n} — cross-validated (training set)", fontweight="bold")
    a.text(.04, .94, f"R² = {r2_score(d.y, d.oof):.3f}\nRMSE = {mean_squared_error(d.y, d.oof)**.5:.2f}", transform=a.transAxes, va="top", fontsize=9)
d = pd.read_csv(RES / "cv_oof_RF.csv"); cm = d.groupby("bond_type").y.transform("mean")
sk = [1 - ((g.y - g.oof) ** 2).sum() / ((g.y - g.y.mean()) ** 2).sum() for _, g in d.groupby("bond_type")]
names = [k for k, _ in d.groupby("bond_type")]
ax[2].bar(names, sk, color=[COL[n] for n in names]); ax[2].axhline(0, c="k", lw=.8); ax[2].set_ylabel("Within-class R² (RF, CV)"); ax[2].tick_params(axis="x", rotation=45)
ax[2].set_title("Within-class skill", fontweight="bold")
plt.tight_layout(); plt.savefig(RES / "fig3_cv_parity.png"); print("saved", RES / "fig3_cv_parity.png")
