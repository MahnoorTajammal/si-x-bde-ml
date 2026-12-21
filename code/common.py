"""Shared utilities for the Si-X BDE revision analyses (reproducible splits & models)."""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
import os
DATA = ROOT / os.environ.get("SI_DATA", "data")          # e.g. SI_DATA=data_clean
RES = ROOT / os.environ.get("SI_RES", "results")          # e.g. SI_RES=results_clean
RES.mkdir(exist_ok=True)
SEED = 42
META = ("compound_id", "SMILES", "bond_type", "BDE_kcal_mol")
BOND_TYPES = ["Si-C","Si-N","Si-O","Si-F","Si-H","Si-S","Si-Cl","Si-Br","Si-I","Si-Si"]
# the two descriptors that are constant within a bond class (bond-identity encodings)
IDENTITY = ["EL_x_electronegativity", "EL_si_x_radius_sum"]

def load():
    tr = pd.read_csv(DATA / "Si-Training-Dataset.csv")
    te = pd.read_csv(DATA / "Si-Test-Dataset.csv")
    feats = [c for c in tr.columns if c not in META]
    return tr, te, feats

def metrics(y, p):
    return dict(R2=r2_score(y, p), RMSE=mean_squared_error(y, p) ** .5, MAE=mean_absolute_error(y, p))

def make_models(seed=SEED):
    """Hyper-parameters as reported in the manuscript Methods."""
    return {
        "RF": lambda: RandomForestRegressor(n_estimators=300, max_features=0.6, random_state=seed, n_jobs=-1),
        "XGBoost": lambda: XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.8,
                                        colsample_bytree=0.8, random_state=seed, n_jobs=-1),
        "SVR": lambda: SVR(kernel="rbf", C=10, epsilon=0.1, gamma="scale"),
        "MLP": lambda: MLPRegressor(hidden_layer_sizes=(128, 64, 32), early_stopping=True, validation_fraction=0.1,
                                    max_iter=1000, random_state=seed),
        "GPR": lambda: GaussianProcessRegressor(ConstantKernel() * RBF() + WhiteKernel(), n_restarts_optimizer=3,
                                                normalize_y=True, random_state=seed),
    }

def class_mean_predict(train_df, test_df):
    m = train_df.groupby("bond_type").BDE_kcal_mol.mean()
    return test_df.bond_type.map(m).values

def fit_predict(name, Xtr, ytr, Xte, seed=SEED):
    sc = StandardScaler().fit(Xtr)
    mdl = make_models(seed)[name]()
    mdl.fit(sc.transform(Xtr), ytr)
    return mdl.predict(sc.transform(Xte))
