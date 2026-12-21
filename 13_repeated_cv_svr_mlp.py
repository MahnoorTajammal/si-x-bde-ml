"""Repeated 5x3-fold CV RMSE for SVR and MLP (fixed settings) -> results/repeated_cv_svr_mlp.csv (used by the summary heatmap, script 12)."""
import numpy as np, pandas as pd
from sklearn.model_selection import RepeatedKFold
from common import *
tr, te, feats = load(); X, y = tr[feats].values, tr.BDE_kcal_mol.values; out = {}
for n in ["SVR", "MLP"]:
    r = [metrics(y[b], fit_predict(n, X[a], y[a], X[b]))["RMSE"] for a, b in RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEED).split(X)]
    out[n] = (np.mean(r), np.std(r, ddof=1)); print(n, np.round(out[n], 2))
pd.DataFrame(out, index=["mean", "sd"]).T.to_csv(RES / "repeated_cv_svr_mlp.csv")
