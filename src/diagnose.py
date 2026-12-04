"""Sanity check of the processed data: is there ANY signal, and do ids line up?
Usage: python -m src.diagnose"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import config as C
from src.features import build_X, load_nodes


def main():
    p = C.PROC / "stats.json"
    print("stats.json:", json.load(open(p)) if p.exists() else "MISSING")
    nodes = load_nodes()
    e = pd.read_parquet(C.PROC / "edges.parquet")
    print(f"\nnodes={len(nodes):,}  edges={len(e):,}  avg out-degree={len(e) / max(len(nodes), 1):.2f}")
    print("graph file used:", C.HOSTGRAPH_FILE.name, "| exists:", C.HOSTGRAPH_FILE.exists())
    hn = pd.read_csv(C.HOSTNAMES_FILE, sep=" ", header=None, names=["host_id", "hostname"], dtype=str)
    print(f"hostnames file: {len(hn):,} hosts, id range {hn.host_id.astype(int).min()}..{hn.host_id.astype(int).max()}")
    print("original host_id range in nodes:", int(nodes.host_id.min()), "..", int(nodes.host_id.max()),
          "| dense id range:", int(nodes.id.min()), "..", int(nodes.id.max()))

    lab = nodes[nodes.label.notna()]
    X = build_X("clean", C.SEEDS[0], use_rank=True).iloc[:len(nodes)]
    X = X.loc[lab.id.values]
    y = lab.label.astype(int).values
    print(f"\nlabeled hosts={len(lab):,}  spam={int(y.sum())}  ({y.mean():.3f})")
    iso = ((X.log_indeg == 0) & (X.log_outdeg == 0)).mean()
    print(f"labeled hosts with NO links at all: {iso:.1%}   (should be small; large => ids do not line up)")
    print("\nper-class medians (0 = nonspam, 1 = spam):")
    base = ["log_indeg", "log_outdeg", "log_pagerank", "log_trustrank", "log_pr_over_trust"]
    print(X[base].groupby(y).median().round(3).to_string())
    print("\nsingle-feature AUC-ROC on labeled hosts (0.5 = no signal; >0.6 or <0.4 = signal):")
    cols = list(X.columns)
    aucs = {c: roc_auc_score(y, X[c].fillna(X[c].median())) for c in cols}
    for c, a in sorted(aucs.items(), key=lambda t: -abs(t[1] - 0.5))[:12]:
        print(f"  {c:40s} {a:.3f}")
    print("\nmax |AUC-0.5| over all features:", round(max(abs(a - 0.5) for a in aucs.values()), 3))
    print("dataset feature columns present:", len([c for c in cols if c.startswith("f_")]))
    print("\nsample spam hosts:")
    s = lab[lab.label == 1].head(4)
    for _, r in s.iterrows():
        print(f"  host_id={int(r.host_id)} {r.get('hostname', '')}  indeg={int(np.expm1(X.loc[r.id, 'log_indeg']))}")


if __name__ == "__main__":
    main()
