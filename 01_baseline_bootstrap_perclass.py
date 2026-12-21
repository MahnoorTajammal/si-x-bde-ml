"""Reviewer 1 (class-mean baseline, per-class errors, variability) & Reviewer 2 comments 1, 6c, 8, 9.
Outputs -> results/*.csv"""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, cross_val_predict
from scipy import stats
from common import *

tr, te, feats = load()
Xtr, ytr, Xte, yte = tr[feats].values, tr.BDE_kcal_mol.values, te[feats].values, te.BDE_kcal_mol.values
rng = np.random.default_rng(SEED)

preds = {"Class-mean baseline": class_mean_predict(tr, te)}
for n in ["RF", "XGBoost", "SVR", "MLP", "GPR"]:
    preds[n] = fit_predict(n, Xtr, ytr, Xte)
pd.DataFrame(preds).assign(y=yte, bond_type=te.bond_type.values, compound_id=te.compound_id.values)\
  .to_csv(RES / "test_predictions.csv", index=False)

# --- 1. overall metrics + 95% bootstrap CI (2000 resamples of the 200 test compounds)
B = 2000; idx = rng.integers(0, len(yte), (B, len(yte)))
rows = []
for n, p in preds.items():
    m = metrics(yte, p)
    rm = np.sqrt(((yte[idx] - p[idx]) ** 2).mean(1))
    r2 = np.array([r2_score(yte[i], p[i]) for i in idx])
    mae = np.abs(yte[idx] - p[idx]).mean(1)
    rows.append(dict(model=n, **m, RMSE_lo=np.percentile(rm, 2.5), RMSE_hi=np.percentile(rm, 97.5),
                     R2_lo=np.percentile(r2, 2.5), R2_hi=np.percentile(r2, 97.5),
                     MAE_lo=np.percentile(mae, 2.5), MAE_hi=np.percentile(mae, 97.5)))
overall = pd.DataFrame(rows); overall.to_csv(RES / "overall_with_bootstrap_ci.csv", index=False)
print(overall.round(3).to_string(index=False))

# --- 2. paired bootstrap of RMSE differences vs RF
rows = []
names = [n for n in preds if n != "RF"]
for n in names:
    d = np.sqrt(((yte[idx] - preds[n][idx]) ** 2).mean(1)) - np.sqrt(((yte[idx] - preds["RF"][idx]) ** 2).mean(1))
    rows.append(dict(comparison=f"{n} - RF (RMSE)", mean_diff=d.mean(), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5),
                     p_two_sided=2 * min((d <= 0).mean(), (d >= 0).mean())))
paired = pd.DataFrame(rows); paired.to_csv(RES / "paired_bootstrap_vs_RF.csv", index=False)
print(paired.round(3).to_string(index=False))

# --- 3. per-bond-class metrics (R2 within class, RMSE, MAE) and class-mean baseline
rows = []
for b in BOND_TYPES:
    mk = (te.bond_type == b).values
    for n, p in preds.items():
        r = dict(bond=b, model=n, RMSE=mean_squared_error(yte[mk], p[mk]) ** .5, MAE=mean_absolute_error(yte[mk], p[mk]),
                 R2_within=r2_score(yte[mk], p[mk]))
        rows.append(r)
pc = pd.DataFrame(rows); pc.to_csv(RES / "per_class_metrics.csv", index=False)
print(pc.pivot(index="bond", columns="model", values="RMSE").loc[BOND_TYPES].round(2).to_string())
print(pc.pivot(index="bond", columns="model", values="R2_within").loc[BOND_TYPES].round(2).to_string())

# --- 4. pooled within-class skill: fraction of within-class variance explained (relative to class mean)
cm = preds["Class-mean baseline"]
rows = []
for n, p in preds.items():
    sse = ((yte - p) ** 2).sum(); sse0 = ((yte - cm) ** 2).sum()
    rows.append(dict(model=n, within_class_skill=1 - sse / sse0))
pd.DataFrame(rows).to_csv(RES / "within_class_skill_vs_baseline.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))

# --- 5. training vs CV RMSE for RF / XGBoost (Reviewer 2, comment 9)
rows = []
kf = KFold(5, shuffle=True, random_state=SEED)
for n in ["RF", "XGBoost"]:
    sc = StandardScaler().fit(Xtr); mdl = make_models()[n]().fit(sc.transform(Xtr), ytr)
    tr_rmse = mean_squared_error(ytr, mdl.predict(sc.transform(Xtr))) ** .5
    oof = np.zeros(len(ytr))
    for a, b_ in kf.split(Xtr):
        s = StandardScaler().fit(Xtr[a]); m = make_models()[n]().fit(s.transform(Xtr[a]), ytr[a])
        oof[b_] = m.predict(s.transform(Xtr[b_]))
    rows.append(dict(model=n, train_RMSE=tr_rmse, pooled_CV_RMSE=mean_squared_error(ytr, oof) ** .5, ratio=mean_squared_error(ytr, oof) ** .5 / tr_rmse))
    pd.DataFrame({"y": ytr, "oof": oof, "bond_type": tr.bond_type}).to_csv(RES / f"cv_oof_{n}.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False)); pd.DataFrame(rows).to_csv(RES / "train_vs_cv_rmse.csv", index=False)

# --- 6. outlier statistics for RF residuals (|z|>2) and expected rate under normality / per-class SD
res = yte - preds["RF"]; z = (res - res.mean()) / res.std()
n_out = int((np.abs(z) > 2).sum())
print("RF outliers |z|>2:", n_out, "expected under normal:", 200 * 2 * (1 - stats.norm.cdf(2)),
      "binomial P(X>=n):", 1 - stats.binom.cdf(n_out - 1, 200, 2 * (1 - stats.norm.cdf(2))))
o = te.assign(pred=preds["RF"], res=res, z=z)[np.abs(z) > 2][["compound_id", "SMILES", "bond_type", "BDE_kcal_mol", "pred", "res", "z"]]
o.to_csv(RES / "rf_outliers.csv", index=False); print(o.round(2).to_string(index=False))
print(tr.groupby("bond_type").BDE_kcal_mol.std().round(2).to_dict())
