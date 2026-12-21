"""GNN model definition COPIED VERBATIM from the original notebook (cell 9): featurisation, dataset, collate, MPLayer, BDE_GNN."""
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from rdkit import Chem

# ── 1. Atom / bond featurisation ──────────────────────────────────────────────
ATOM_LIST = ["C", "Si", "N", "O", "F", "S", "Cl", "Br", "I", "H"]
BOND_TYPE_LIST = ["Si-C", "Si-N", "Si-O", "Si-F", "Si-H",
                  "Si-S", "Si-Cl", "Si-Br", "Si-I", "Si-Si"]

def atom_features(atom):
    """One-hot element + degree + formal charge + aromaticity."""
    elem = atom.GetSymbol()
    elem_oh = [1.0 if elem == e else 0.0 for e in ATOM_LIST]
    extra = [
        atom.GetDegree() / 4.0,
        atom.GetFormalCharge(),
        1.0 if atom.GetIsAromatic() else 0.0,
        atom.GetTotalNumHs() / 4.0,
    ]
    return elem_oh + extra

ATOM_FEAT_DIM = len(ATOM_LIST) + 4

def mol_to_graph(smiles):
    """Convert SMILES -> (node_features, edge_index, edge_features)."""
    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)  # explicit H so Si-H bonds are represented as edges

    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float32)

    edges = []
    edge_attr = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bt = bond.GetBondTypeAsDouble()
        edges.append((i, j)); edge_attr.append([bt])
        edges.append((j, i)); edge_attr.append([bt])

    if len(edges) == 0:  # safety for single-atom edge case
        edges = [(0, 0)]
        edge_attr = [[0.0]]

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    edge_attr  = torch.tensor(edge_attr, dtype=torch.float32)
    return x, edge_index, edge_attr


# ── 2. Dataset ─────────────────────────────────────────────────────────────────
class BDEGraphDataset(Dataset):
    def __init__(self, df, bond_type_encoder):
        self.smiles    = df["SMILES"].tolist()
        self.y         = df["BDE_kcal_mol"].values.astype(np.float32)
        self.bond_type = df["bond_type"].tolist()
        self.bte       = bond_type_encoder
        self.graphs    = [mol_to_graph(s) for s in self.smiles]

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, idx):
        x, edge_index, edge_attr = self.graphs[idx]
        bt_onehot = torch.zeros(len(BOND_TYPE_LIST))
        bt_onehot[self.bte[self.bond_type[idx]]] = 1.0
        y = torch.tensor(self.y[idx], dtype=torch.float32)
        return x, edge_index, edge_attr, bt_onehot, y


def collate_fn(batch):
    """Manual batching for variable-sized graphs (no torch_geometric dependency)."""
    xs, edge_indices, edge_attrs, bts, ys = zip(*batch)
    node_counts = [x.size(0) for x in xs]
    offsets = np.cumsum([0] + list(node_counts[:-1]))

    x_batch = torch.cat(xs, dim=0)
    edge_index_batch = torch.cat(
        [ei + off for ei, off in zip(edge_indices, offsets)], dim=1
    )
    edge_attr_batch = torch.cat(edge_attrs, dim=0)

    # graph assignment vector for global pooling
    batch_vec = torch.cat([
        torch.full((n,), i, dtype=torch.long) for i, n in enumerate(node_counts)
    ])

    bt_batch = torch.stack(bts)
    y_batch  = torch.stack(ys)
    return x_batch, edge_index_batch, edge_attr_batch, batch_vec, bt_batch, y_batch


# ── 3. Custom Message-Passing GNN layer ───────────────────────────────────────
class MPLayer(nn.Module):
    """Simple message passing: aggregate neighbour features, then update."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(in_dim * 2 + 1, out_dim), nn.ReLU(),
            nn.Linear(out_dim, out_dim)
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(in_dim + out_dim, out_dim), nn.ReLU()
        )

    def forward(self, x, edge_index, edge_attr):
        src, dst = edge_index[0], edge_index[1]
        msg_input = torch.cat([x[src], x[dst], edge_attr], dim=1)
        messages  = self.msg_mlp(msg_input)

        agg = torch.zeros(x.size(0), messages.size(1), device=x.device)
        agg.index_add_(0, dst, messages)

        out = self.update_mlp(torch.cat([x, agg], dim=1))
        return out


class BDE_GNN(nn.Module):
    def __init__(self, node_feat_dim, bond_type_dim, hidden_dim=64, n_layers=3):
        super().__init__()
        self.embed = nn.Linear(node_feat_dim, hidden_dim)
        self.layers = nn.ModuleList([
            MPLayer(hidden_dim, hidden_dim) for _ in range(n_layers)
        ])
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim * 2 + bond_type_dim, 128), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x, edge_index, edge_attr, batch_vec, bt_onehot):
        h = F.relu(self.embed(x))
        for layer in self.layers:
            h = h + F.relu(layer(h, edge_index, edge_attr))   # residual connection

        n_graphs = batch_vec.max().item() + 1
        mean_pool = torch.zeros(n_graphs, h.size(1), device=h.device)
        max_pool  = torch.full((n_graphs, h.size(1)), -1e9, device=h.device)
        counts    = torch.zeros(n_graphs, device=h.device)

        mean_pool.index_add_(0, batch_vec, h)
        counts.index_add_(0, batch_vec, torch.ones_like(batch_vec, dtype=torch.float32))
        mean_pool = mean_pool / counts.unsqueeze(1).clamp(min=1)

        for g in range(n_graphs):
            mask = batch_vec == g
            if mask.any():
                max_pool[g] = h[mask].max(dim=0).values

        pooled = torch.cat([mean_pool, max_pool], dim=1)
        pooled = torch.cat([pooled, bt_onehot], dim=1)
        return self.readout(pooled).squeeze(-1)


