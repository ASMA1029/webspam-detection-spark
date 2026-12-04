"""Shared evaluation: one function, used for every model (fair comparison).

Metrics on the TEST hosts of each split seed: AUC-PR (spam = positive class), recall at fixed FPR,
and precision/recall/F1. Thresholds are chosen on the CLEAN validation hosts only and then kept fixed
for attacked graphs (a deployed detector does not get to re-tune after the attack). Test labels never
influence a threshold.

Score files: results/scores/<model>__<cond>__s<seed>.parquet with columns (id, score); higher = more spam.
Usage: python -m src.evaluate
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

from src import config as C


def recall_at_fpr(val_y, val_s, test_y, test_s, fpr):
    thr = np.quantile(val_s[val_y == 0], 1 - fpr)
    return float((test_s[test_y == 1] > thr).mean())


def best_f1_threshold(val_y, val_s):
    cands = np.unique(np.quantile(val_s, np.linspace(0.5, 0.999, 200)))
    f1s = [precision_recall_fscore_support(val_y, val_s > t, average="binary", zero_division=0)[2] for t in cands]
    return cands[int(np.argmax(f1s))]


def evaluate_model(model, seed, nodes):
    """Returns list of metric rows, one per condition found for this model and seed."""
    split = nodes[f"split_{seed}"].values
    y = nodes.label.values
    val_m, test_m = split == "val", split == "test"
    clean_f = C.SCORES / f"{model}__clean__s{seed}.parquet"
    if not clean_f.exists():
        return []
    clean = pd.read_parquet(clean_f).set_index("id").score
    vy, vs = y[val_m].astype(int), clean.reindex(nodes.id[val_m]).values
    thr_f1 = best_f1_threshold(vy, vs)
    rows = []
    for f in sorted(C.SCORES.glob(f"{model}__*__s{seed}.parquet")):
        cond = f.name.split("__")[1]
        s = pd.read_parquet(f).set_index("id").score
        ts = s.reindex(nodes.id[test_m]).values
        ty = y[test_m].astype(int)
        p, r, f1, _ = precision_recall_fscore_support(ty, ts > thr_f1, average="binary", zero_division=0)
        row = {"model": model, "cond": cond, "seed": seed,
               "auc_pr": average_precision_score(ty, ts), "auc_roc": roc_auc_score(ty, ts),
               "precision": p, "recall": r, "f1": f1}
        for fp in C.FPR_TARGETS:
            row[f"recall@fpr{int(fp * 100)}"] = recall_at_fpr(vy, vs, ty, ts, fp)
        if cond != "clean":
            row["farm_seen_in_aug"] = cond.split("_")[0] in C.AUG_TRAIN_TYPES
        if cond != "clean":                       # evasion of the ATTACKED hosts (threshold from clean validation)
            mp = C.ATTACK_DIR / f"{cond}_s{seed}" / "meta.json"
            if mp.exists():
                tg = np.array(json.load(open(mp))["targets"], dtype=int)
                tg = tg[tg < len(nodes)]
                for fp in C.FPR_TARGETS:
                    thr = np.quantile(vs[vy == 0], 1 - fp)
                    row[f"tgt_recall@fpr{int(fp * 100)}"] = float((s.reindex(tg).values > thr).mean())
                    row[f"tgt_recall_clean@fpr{int(fp * 100)}"] = float((clean.reindex(tg).values > thr).mean())
                bg = np.array(json.load(open(mp)).get("benign_targets", []), dtype=int)
                bg = bg[bg < len(nodes)]
                if len(bg):                                  # attacked NONSPAM hosts: does the attack make them look spammy?
                    for fp in C.FPR_TARGETS:
                        thr = np.quantile(vs[vy == 0], 1 - fp)
                        row[f"ben_fpr@fpr{int(fp * 100)}"] = float((s.reindex(bg).values > thr).mean())
                        row[f"ben_fpr_clean@fpr{int(fp * 100)}"] = float((clean.reindex(bg).values > thr).mean())
                    # can the model still tell attacked SPAM from attacked NONSPAM? (0.5 = cannot; compare with the clean scores)
                    both = np.concatenate([tg, bg])
                    lab = np.r_[np.ones(len(tg)), np.zeros(len(bg))]
                    row["att_auc"] = float(roc_auc_score(lab, s.reindex(both).values))
                    row["att_auc_clean"] = float(roc_auc_score(lab, clean.reindex(both).values))
        rows.append(row)
    return rows


def main():
    nodes = pd.read_parquet(C.PROC / "nodes.parquet")
    models = sorted({f.name.split("__")[0] for f in C.SCORES.glob("*.parquet")})
    rows = []
    for m in models:
        for s in C.SEEDS:
            rows += evaluate_model(m, s, nodes)
    df = pd.DataFrame(rows)
    df.to_csv(C.RES / "metrics_all.csv", index=False)
    cols = ["auc_pr", "auc_roc", "f1"] + [f"recall@fpr{int(f * 100)}" for f in C.FPR_TARGETS]
    cols += [c for c in df.columns if c.startswith(("tgt_", "ben_", "att_"))]
    g = df.groupby(["model", "cond"])[cols].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g["n_seeds"] = df.groupby(["model", "cond"]).size()
    g.reset_index().to_csv(C.RES / "summary.csv", index=False)
    clean = g.xs("clean", level="cond")[["auc_pr_mean", "auc_pr_std", "recall@fpr1_mean", "recall@fpr5_mean"]]
    print("\n== Clean-graph results (mean over seeds) ==\n", clean.round(3).to_string())
    print("\nWrote results/metrics_all.csv and results/summary.csv")


if __name__ == "__main__":
    main()
