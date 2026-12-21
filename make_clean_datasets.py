"""Create ../data_clean/ : the training set WITHOUT the Si-CH2SH labels suspected to be affected by the CH3S. fragment error
(see suspect_training_labels_CH2SH.csv), and the test set with compound_0338 corrected (already in data/Si-Test-Dataset.csv)."""
import pandas as pd, shutil
from pathlib import Path
R = Path(__file__).resolve().parents[1]; (R / "data_clean").mkdir(exist_ok=True)
SUSPECT = ["compound_1192", "compound_1195", "compound_0967", "compound_1191", "compound_0929", "compound_1174", "compound_0953", "compound_1171", "compound_1194"]
tr = pd.read_csv(R / "data/Si-Training-Dataset.csv"); n0 = len(tr); tr = tr[~tr.compound_id.isin(SUSPECT)]
tr.to_csv(R / "data_clean/Si-Training-Dataset.csv", index=False); shutil.copy(R / "data/Si-Test-Dataset.csv", R / "data_clean/Si-Test-Dataset.csv")
print(f"training {n0} -> {len(tr)} compounds; test {len(pd.read_csv(R/'data_clean/Si-Test-Dataset.csv'))}")
print(tr.bond_type.value_counts().to_dict())
