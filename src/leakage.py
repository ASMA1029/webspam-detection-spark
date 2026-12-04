"""Leakage experiment: how much does a naive RANDOM host split inflate results compared with a
domain-GROUPED split? Same model, same features, same data; only the split differs.
Hosts of one domain (www1.x.co.uk, www2.x.co.uk, ...) are near-duplicates, so a random split lets the
model 'recognise' test hosts from their train siblings.
Usage: python -m src.leakage        -> results/leakage.csv
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


def compare_splits(X, y, groups, seeds):
    rows = []
    for s in seeds:
        idx = np.arange(len(y))
        tr_r, te_r = train_test_split(idx, test_size=0.2, stratify=y, random_state=s)
        te_g = next(iter(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, groups)))
        tr_g, te_g = te_g
        for name, tr, te in [("random_split", tr_r, te_r), ("domain_grouped_split", tr_g, te_g)]:
            clf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                         min_samples_leaf=2, n_jobs=-1, random_state=s)
            clf.fit(X[tr], y[tr])
            ap = average_precision_score(y[te], clf.predict_proba(X[te])[:, 1])
            rows.append({"split": name, "seed": s, "auc_pr": ap, "test_hosts": len(te), "test_spam": int(y[te].sum())})
    return pd.DataFrame(rows)


def main():
    from src import config as C
    from src.features import build_X, load_nodes
    from src.splits import domain_group
    nodes = load_nodes()
    X = build_X("clean", C.SEEDS[0], use_rank=False).iloc[:len(nodes)]   # dataset features + degrees only
    lab = nodes.label.notna().values
    X = X[lab].fillna(X[lab].median()).values
    y = nodes.label[lab].astype(int).values
    groups = nodes.group[lab].values if "group" in nodes else nodes.id[lab].values
    df = compare_splits(X, y, groups, C.SEEDS)
    df.to_csv(C.RES / "leakage.csv", index=False)
    print(df.groupby("split").auc_pr.agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    main()
