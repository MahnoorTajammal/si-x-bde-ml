"""GNN under the same protocol as the other models: several seeds on the fixed external test set + K-fold CV on the training set.
Model/training recipe copied from the original notebook (cell 9): hidden 64, 3 MP layers, Adam 1e-3 (wd 1e-5), ReduceLROnPlateau,
SmoothL1, batch 32, <=120 epochs, patience 20, random 90/10 split of the TRAINING portion for early stopping.
RUN IN COLAB (needs PyTorch + RDKit; not tested in the authoring sandbox).  GNN input = element/degree/H-count features + one-hot bond type
(i.e. it knows the bond CLASS but not which Si-X site was cleaved) -- say so in the manuscript."""
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold
from common import *
from _gnn_lib import BDEGraphDataset, collate_fn, BDE_GNN, ATOM_FEAT_DIM, BOND_TYPE_LIST

N_SEEDS, CV_FOLDS = 5, 5            # raise N_SEEDS to 10 if time allows
dev = "cuda" if torch.cuda.is_available() else "cpu"
bte = {b: i for i, b in enumerate(BOND_TYPE_LIST)}

def fit_predict_gnn(df_tr, df_ev, seed, epochs=120, patience=20):
    torch.manual_seed(seed); np.random.seed(seed)
    sh = df_tr.sample(frac=1.0, random_state=seed).reset_index(drop=True); nv = int(len(sh) * 0.1)
    va, tr = sh.iloc[:nv].reset_index(drop=True), sh.iloc[nv:].reset_index(drop=True)
    mu, sd = tr.BDE_kcal_mol.mean(), tr.BDE_kcal_mol.std(ddof=0)
    L = lambda d, bs, sh_: DataLoader(BDEGraphDataset(d, bte), batch_size=bs, shuffle=sh_, collate_fn=collate_fn)
    ltr, lva, lev = L(tr, 32, True), L(va, 64, False), L(df_ev, 64, False)
    net = BDE_GNN(ATOM_FEAT_DIM, len(BOND_TYPE_LIST), hidden_dim=64, n_layers=3).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=8, factor=0.5); lossf = nn.SmoothL1Loss()
    best, bad, state = float("inf"), 0, None
    for ep in range(epochs):
        net.train()
        for x, ei, ea, bv, bt, y in ltr:
            x, ei, ea, bv, bt, y = [t.to(dev) for t in (x, ei, ea, bv, bt, y)]
            opt.zero_grad(); lossf(net(x, ei, ea, bv, bt), (y - mu) / sd).backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval(); v = 0.0
        with torch.no_grad():
            for x, ei, ea, bv, bt, y in lva:
                x, ei, ea, bv, bt, y = [t.to(dev) for t in (x, ei, ea, bv, bt, y)]
                v += lossf(net(x, ei, ea, bv, bt), (y - mu) / sd).item() * y.size(0)
        v /= len(va); sch.step(v)
        if v < best: best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    net.load_state_dict(state); net.eval(); P = []
    with torch.no_grad():
        for x, ei, ea, bv, bt, y in lev:
            x, ei, ea, bv, bt = [t.to(dev) for t in (x, ei, ea, bv, bt)]
            P += (net(x, ei, ea, bv, bt).cpu().numpy() * sd + mu).tolist()
    return np.array(P)

tr, te, _ = load(); yte = te.BDE_kcal_mol.values
rows, P = [], []
for s in range(N_SEEDS):
    p = fit_predict_gnn(tr, te, s); P.append(p); rows.append(dict(seed=s, **metrics(yte, p))); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(RES / "gnn_seeds_test.csv", index=False); np.save(RES / "gnn_test_pred_mean.npy", np.mean(P, 0))
cv = []
for k, (a, b) in enumerate(KFold(CV_FOLDS, shuffle=True, random_state=SEED).split(tr)):
    p = fit_predict_gnn(tr.iloc[a].reset_index(drop=True), tr.iloc[b].reset_index(drop=True), k)
    cv.append(dict(fold=k, RMSE=metrics(tr.BDE_kcal_mol.values[b], p)["RMSE"])); print(cv[-1], flush=True)
pd.DataFrame(cv).to_csv(RES / "gnn_cv.csv", index=False); print(pd.DataFrame(cv).RMSE.agg(["mean", "std"]))
