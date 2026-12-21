"""Nested CV (outer 5-fold x 1 repeat, inner 3-fold GridSearchCV) with the grids reported in the SI (Reviewer 2 comments 6b, 12).
usage: python 03_nested_cv_tuning.py RF XGBoost SVR MLP"""
import sys, json, numpy as np, pandas as pd
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
from common import *

GRIDS = {
  "RF":      (lambda: RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1),
              {"randomforestregressor__max_features": [0.3, 0.6, 1.0], "randomforestregressor__min_samples_leaf": [1, 2, 4]}),
  "XGBoost": (lambda: XGBRegressor(n_estimators=300, subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=-1),
              {"xgbregressor__learning_rate": [0.03, 0.05, 0.1], "xgbregressor__max_depth": [3, 5, 7]}),
  "SVR":     (lambda: SVR(kernel="rbf", gamma="scale"),
              {"svr__C": [1, 10, 100], "svr__epsilon": [0.1, 1.0]}),
  "MLP":     (lambda: MLPRegressor(early_stopping=True, validation_fraction=0.1, max_iter=1000, random_state=SEED),
              {"mlpregressor__hidden_layer_sizes": [(64, 32), (128, 64, 32)], "mlpregressor__alpha": [1e-4, 1e-2]}),
}
tr, te, feats = load()
X, y = tr[feats].values, tr.BDE_kcal_mol.values
rows, chosen = [], {}
for name in sys.argv[1:]:
    mk, grid = GRIDS[name]; est = make_pipeline(StandardScaler(), mk()); rmses = []; chosen[name] = []
    for k, (a, b) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(X)):
        gs = GridSearchCV(est, grid, cv=3, scoring="neg_root_mean_squared_error", n_jobs=1).fit(X[a], y[a])
        rm = mean_squared_error(y[b], gs.predict(X[b])) ** .5; rmses.append(rm)
        chosen[name].append({k_.split("__")[1]: str(v) for k_, v in gs.best_params_.items()})
    rows.append(dict(model=name, nestedCV_RMSE_mean=np.mean(rmses), nestedCV_RMSE_sd=np.std(rmses, ddof=1)))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(RES / f"nested_cv_{'_'.join(sys.argv[1:])}.csv", index=False)
json.dump({"grids": {k: {kk.split('__')[1]: [str(x) for x in vv] for kk, vv in GRIDS[k][1].items()} for k in sys.argv[1:]},
           "selected_per_outer_fold": chosen}, open(RES / f"nested_cv_{'_'.join(sys.argv[1:])}_params.json", "w"), indent=1)
