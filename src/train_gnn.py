"""Step 5. GNN baselines (PyTorch Geometric): GraphSAGE or GAT, with and without rank features.

Models written to results/scores/:  gnn (no rank features)  and  gnn_rank (PageRank/TrustRank added).
Trained once per split seed on the CLEAN graph, early-stopped on validation AUC-PR, then applied FROZEN
to attacked graphs (graph + recomputed rank features change; weights and scaler do not).
Full-batch training; fine for UK2007 on CPU. Edges are used in both directions.
Usage: python -m src.train_gnn --arch sage --seeds 0 1 2 3 4
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn
from sklearn.metrics import average_precision_score
from torch_geometric.nn import GATConv, SAGEConv

from src import config as C
from src.baselines import save_scores
from src.common import stage
from src.features import build_X, edges_path, list_conditions, load_nodes


class Net(torch.nn.Module):
    def __init__(self, d_in, arch, hidden=C.GNN_HIDDEN):
        super().__init__()
        if arch == "gat":
            self.c1 = GATConv(d_in, hidden // 4, heads=4)
            self.c2 = GATConv(hidden, hidden // 4, heads=4)
        else:
            self.c1, self.c2 = SAGEConv(d_in, hidden), SAGEConv(hidden, hidden)
        self.out = torch.nn.Linear(hidden, 1)

    def forward(self, x, ei):
        x = Fn.dropout(Fn.relu(self.c1(x, ei)), 0.3, self.training)
        x = Fn.relu(self.c2(x, ei))
        return self.out(x).squeeze(-1)


def graph_tensors(cond, seed, use_rank, mu, sd, med):
    X = build_X(cond, seed, use_rank)
    X = ((X.fillna(med) - mu) / sd).fillna(0.0)
    e = pd.read_parquet(edges_path(cond, seed))[["src", "dst"]].values.T
    ei = torch.tensor(np.concatenate([e, e[::-1]], axis=1), dtype=torch.long)
    return torch.tensor(X.values, dtype=torch.float32), ei


def run(seed, use_rank, arch, nodes):
    N0 = len(nodes)
    torch.manual_seed(seed); np.random.seed(seed)
    split = nodes[f"split_{seed}"].values
    y = torch.tensor(np.nan_to_num(nodes.label.values.astype(float)), dtype=torch.float32)
    m = {k: torch.tensor(split == k) for k in ["train", "val", "test"]}
    Xc = build_X("clean", seed, use_rank).iloc[:N0]
    med, mu = Xc[split == "train"].median(), Xc[split == "train"].mean()
    sd = Xc[split == "train"].std().replace(0, 1)
    x, ei = graph_tensors("clean", seed, use_rank, mu, sd, med)
    model = Net(x.shape[1], arch)
    opt = torch.optim.Adam(model.parameters(), lr=C.GNN_LR, weight_decay=5e-4)
    pos_w = torch.tensor((1 - y[m["train"]].mean()) / y[m["train"]].mean().clamp(min=1e-6))
    best, best_state, bad = -1, None, 0
    for ep in range(C.GNN_EPOCHS):
        model.train(); opt.zero_grad()
        out = model(x, ei)
        Fn.binary_cross_entropy_with_logits(out[:N0][m["train"]], y[m["train"]], pos_weight=pos_w).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            s = model(x, ei)[:N0]
        ap = average_precision_score(y[m["val"]].numpy(), s[m["val"]].numpy())
        if ap > best:
            best, bad, best_state = ap, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= C.GNN_PATIENCE:
                break
    model.load_state_dict(best_state); model.eval()
    name = "gnn_rank" if use_rank else "gnn"
    C.MODELS.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best_state, "mu": mu, "sd": sd, "med": med}, C.MODELS / f"{name}_{arch}_s{seed}.pt")
    for cond in list_conditions(seed):
        xc, eic = graph_tensors(cond, seed, use_rank, mu, sd, med)
        with torch.no_grad():
            sc = model(xc, eic)[:N0].numpy()
        save_scores(name, cond, seed, nodes.id.values, sc)
    print(f"seed {seed} {name}: best val AUC-PR {best:.3f}")


def score_only(seed, use_rank, arch, nodes):
    """Score every available condition with the SAVED model of this seed (no retraining). Use after generating new attack graphs."""
    N0 = len(nodes)
    name = "gnn_rank" if use_rank else "gnn"
    ck = torch.load(C.MODELS / f"{name}_{arch}_s{seed}.pt", weights_only=False)
    mu, sd, med = ck["mu"], ck["sd"], ck["med"]
    x, _ = graph_tensors("clean", seed, use_rank, mu, sd, med)
    model = Net(x.shape[1], arch)
    model.load_state_dict(ck["state"]); model.eval()
    for cond in list_conditions(seed):
        xc, eic = graph_tensors(cond, seed, use_rank, mu, sd, med)
        with torch.no_grad():
            sc = model(xc, eic)[:N0].numpy()
        save_scores(name, cond, seed, nodes.id.values, sc)
    print(f"seed {seed} {name}: scored {len(list_conditions(seed))} conditions with the saved model")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["sage", "gat"], default="sage")
    ap.add_argument("--seeds", type=int, nargs="+", default=C.SEEDS)
    ap.add_argument("--score_only", action="store_true", help="do not retrain; score all conditions with the saved models")
    a = ap.parse_args()
    nodes = load_nodes()
    for s in a.seeds:
        for use_rank in (False, True):
            if a.score_only:
                score_only(s, use_rank, a.arch, nodes)
                continue
            with stage("train_gnn", None, seed=s, rank=use_rank, arch=a.arch):
                run(s, use_rank, a.arch, nodes)


if __name__ == "__main__":
    main()
