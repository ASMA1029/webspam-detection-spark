"""Step 4. Ranking-only baselines and the feature-based classifiers.

Models written to results/scores/:
  rank_pagerank, rank_trust, rank_ratio - ranking-only spam scores ([3]-style)
  clf_feat      RF on dataset features + degrees
  clf_rank      + PageRank/TrustRank features                       (rank-augmented)
  clf_full      + MinHash/LSH near-duplicate features (Spark)       (proposed feature engine)
  clf_full_aug  clf_full trained ALSO on attacked copies of TRAIN spam hosts (attack-augmented training)
All classifiers are trained once per split seed on the CLEAN graph (plus augmentation rows for *_aug) and then
applied FROZEN to attacked graphs. Farm types in config.AUG_TRAIN_TYPES are seen during augmentation; the rest are unseen.
Usage: python -m src.baselines
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src import config as C
from src.common import stage
from src.features import (build_X, condition_dir, list_aug_conditions, list_conditions, load_nodes, lsh_path)

SPECS = [("clf_feat", False, False, False), ("clf_rank", True, False, False),
         ("clf_full", True, True, False), ("clf_full_aug", True, True, True)]   # name, rank, lsh, augment


def save_scores(model, cond, seed, ids, score):
    C.SCORES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": ids, "score": score}).to_parquet(C.SCORES / f"{model}__{cond}__s{seed}.parquet", index=False)


def make_training_set(X_train, y_train, pos_frames, neg_frames=()):
    """Clean TRAIN rows plus attacked copies: attacked spam hosts as spam (label 1) and attacked NONSPAM hosts as
    nonspam (label 0), so that 'being attacked' alone cannot reveal the label."""
    parts, ys = [X_train], [np.asarray(y_train)]
    if len(pos_frames):
        Xp = pd.concat(pos_frames)[X_train.columns]
        parts.append(Xp); ys.append(np.ones(len(Xp), dtype=int))
    if len(neg_frames):
        Xn = pd.concat(neg_frames)[X_train.columns]
        parts.append(Xn); ys.append(np.zeros(len(Xn), dtype=int))
    return pd.concat(parts), np.concatenate(ys)


def aug_rows(seed, use_rank, use_lsh, columns):
    """(attacked spam rows, attacked nonspam rows) from the augmentation graphs of this seed."""
    pos, neg = [], []
    for ac in list_aug_conditions(seed):
        if use_lsh and not lsh_path(ac, seed).exists():
            continue
        meta = json.load(open(condition_dir(ac, seed) / "meta.json"))
        Xa = build_X(ac, seed, use_rank, use_lsh)
        pos.append(Xa.loc[Xa.index.intersection(meta["targets"])][columns])
        if meta.get("benign_targets"):
            neg.append(Xa.loc[Xa.index.intersection(meta["benign_targets"])][columns])
    return pos, neg


def main():
    nodes = load_nodes()
    N0 = len(nodes)
    ids0 = nodes.id.values
    C.MODELS.mkdir(parents=True, exist_ok=True)
    for seed in C.SEEDS:
        conds = list_conditions(seed)
        if "clean" not in conds:
            print(f"seed {seed}: no clean rank features yet, skipping"); continue
        tr = (nodes[f"split_{seed}"] == "train").values
        y = nodes.label.values[tr].astype(int)
        for cond in conds:                                   # ranking-only spam scores (higher = more spam)
            Xr = build_X(cond, seed, use_rank=True).iloc[:N0]
            save_scores("rank_pagerank", cond, seed, ids0, -Xr.log_pagerank.values)
            save_scores("rank_trust", cond, seed, ids0, -Xr.log_trustrank.values)
            save_scores("rank_ratio", cond, seed, ids0, Xr.log_pr_over_trust.values)
        for name, use_rank, use_lsh, augment in SPECS:
            if use_lsh and not lsh_path("clean", seed).exists():
                print(f"seed {seed}: {name} skipped (run python -m src.lsh_features first)"); continue
            Xc = build_X("clean", seed, use_rank, use_lsh).iloc[:N0]
            pos, neg = [], []
            if augment:
                pos, neg = aug_rows(seed, use_rank, use_lsh, list(Xc.columns))
                if not pos:
                    print(f"seed {seed}: {name} skipped (run src.attacks --for_training first)"); continue
            with stage(f"train_{name}", None, seed=seed, aug_spam=int(sum(len(f) for f in pos)), aug_benign=int(sum(len(f) for f in neg))):
                Xt, yt = make_training_set(Xc[tr], y, pos, neg)
                med = Xc[tr].median()
                clf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                             min_samples_leaf=2, n_jobs=-1, random_state=seed)
                clf.fit(Xt.fillna(med).values, yt)
                joblib.dump((clf, med, list(Xc.columns)), C.MODELS / f"{name}_s{seed}.joblib")
            for cond in conds:                               # frozen model, recomputed graph features
                if use_lsh and not lsh_path(cond, seed).exists():
                    continue
                X = build_X(cond, seed, use_rank, use_lsh).iloc[:N0][Xc.columns]
                save_scores(name, cond, seed, ids0, clf.predict_proba(X.fillna(med).values)[:, 1])
        print(f"seed {seed}: done ({len(conds)} conditions)")


if __name__ == "__main__":
    main()
