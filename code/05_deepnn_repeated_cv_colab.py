"""Deep NN (as described in the manuscript) under the SAME protocol as the classical models.
RUN IN COLAB / a machine with PyTorch (not tested in the authoring sandbox). Architecture & training recipe copied from your notebook cell 10.
Outputs: results/deepnn_*.csv  (seeds on the fixed external test set, 5x3 repeated-CV RMSE, permutation importance)"""
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import RepeatedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from common import *

dev = "cpu"
class DeepNN(nn.Module):
    """Identical to DeepBDE_NN in the original notebook (cell 10)."""
    def __init__(s, d, dropout=0.25):
        super().__init__()
        s.block1 = nn.Sequential(nn.Linear(d, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout))
        s.block2 = nn.Sequential(nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout))
        s.block3 = nn.Sequential(nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout * 0.6))
        s.block4 = nn.Sequential(nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU())
        s.out = nn.Linear(32, 1); s.skip = nn.Linear(d, 1)
    def forward(s, x):
        h = s.block4(s.block3(s.block2(s.block1(x))))
        return (s.out(h) + 0.1 * s.skip(x)).squeeze(-1)

def fit_predict_dnn(Xa, ya, Xb, seed, max_epochs=400, patience=40, batch=32):
    """Same recipe as notebook cell 10: scalers fitted on the whole training portion, random 90/10 split of the
    training portion for early stopping (the evaluation fold / test set is never used), AdamW 2e-3, wd 1e-4,
    cosine warm restarts T0=25 (eta_min 1e-5), SmoothL1, grad-clip 1, batch 32, patience 40."""
    torch.manual_seed(seed); np.random.seed(seed)
    sx = StandardScaler().fit(Xa); sy_ = StandardScaler().fit(ya.reshape(-1, 1)); my, sy = float(sy_.mean_[0]), float(sy_.scale_[0])
    Xs, ys = sx.transform(Xa).astype("float32"), ((ya - my) / sy).astype("float32")
    idx = np.random.default_rng(seed).permutation(len(Xs)); nv = int(len(Xs) * 0.1); vi, ti = idx[:nv], idx[nv:]
    T = torch.tensor
    Xt_, yt_, Xv_, yv_ = T(Xs[ti]), T(ys[ti]), T(Xs[vi]), T(ys[vi]); Xb_ = T(sx.transform(Xb).astype("float32"))
    net = DeepNN(Xt_.shape[1]); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=25, T_mult=1, eta_min=1e-5); lossf = nn.SmoothL1Loss()
    best, bad, state = float("inf"), 0, None
    for ep in range(1, max_epochs + 1):
        net.train(); perm = torch.randperm(len(Xt_))
        for i in range(0, len(perm), batch):
            j = perm[i:i + batch]
            if len(j) < 2: continue                      # BatchNorm needs >1 sample
            opt.zero_grad(); lossf(net(Xt_[j]), yt_[j]).backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        sch.step(ep); net.eval()
        with torch.no_grad(): v = lossf(net(Xv_), yv_).item()
        if v < best: best, bad, state = v, 0, {k: x.clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    net.load_state_dict(state); net.eval()
    with torch.no_grad(): return net(Xb_).numpy() * sy + my, (net, sx, my, sy)

tr, te, feats = load(); X, y, Xte, yte = tr[feats].values, tr.BDE_kcal_mol.values, te[feats].values, te.BDE_kcal_mol.values
# (a) 10 seeds on the fixed external test set
rows = []; P = []
for seed in range(10):
    p, _ = fit_predict_dnn(X, y, Xte, seed); P.append(p); rows.append(dict(seed=seed, **metrics(yte, p)))
pd.DataFrame(rows).to_csv(RES / "deepnn_seeds_test.csv", index=False); print(pd.DataFrame(rows).describe().round(3))
np.save(RES / "deepnn_test_pred_mean.npy", np.mean(P, 0))
# (b) repeated 5x3 CV on the training set (same splits as the classical models: SEED=42)
cv = []
for k, (a, b) in enumerate(RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEED).split(X)):
    p, _ = fit_predict_dnn(X[a], y[a], X[b], seed=k); cv.append(dict(fold=k, RMSE=metrics(y[b], p)["RMSE"]))
pd.DataFrame(cv).to_csv(RES / "deepnn_repeated_cv.csv", index=False); print(pd.DataFrame(cv).RMSE.agg(["mean", "std"]))
# (c) permutation importance of the Deep NN on the external test set (seed 0 model)
_, (net, sx, my, sy) = fit_predict_dnn(X, y, Xte, 0)
def pred(Xn):
    with torch.no_grad(): return net(torch.tensor(sx.transform(Xn), dtype=torch.float32)).numpy() * sy + my
base = metrics(yte, pred(Xte))["RMSE"]; rng = np.random.default_rng(SEED); imp = []
for j, f in enumerate(feats):
    d = []
    for _ in range(30):
        Xp = Xte.copy(); Xp[:, j] = rng.permutation(Xp[:, j]); d.append(metrics(yte, pred(Xp))["RMSE"] - base)
    imp.append(dict(feature=f, dRMSE_mean=np.mean(d), dRMSE_sd=np.std(d)))
pd.DataFrame(imp).sort_values("dRMSE_mean", ascending=False).to_csv(RES / "deepnn_permutation_importance.csv", index=False)
# (d) SHAP (KernelExplainer, model-agnostic) -- optional: pip install shap
try:
    import shap
    bg = shap.kmeans(sx.transform(X), 25); ex = shap.KernelExplainer(lambda a: net(torch.tensor(a, dtype=torch.float32)).detach().numpy() * sy + my, bg)
    sv = ex.shap_values(sx.transform(Xte), nsamples=200); np.save(RES / "deepnn_shap_values.npy", sv)
except Exception as e: print("SHAP skipped:", e)
