"""Turns results/*.csv into report figures in results/figures/. Missing inputs are skipped.
Usage: python -m src.make_plots"""
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config as C

LABELS = {"rank_pagerank": "PageRank", "rank_trust": "TrustRank", "rank_ratio": "PR/Trust ratio",
          "clf_feat": "Random forest", "clf_rank": "RF + rank feats", "clf_full": "RF + rank + LSH", "clf_full_aug": "RF + rank + LSH + attack-aug",
          "gnn": "GraphSAGE", "gnn_rank": "GraphSAGE + rank feats"}


def fig_clean(summ, out):
    d = summ[summ.cond == "clean"].set_index("model")
    d = d.loc[[m for m in LABELS if m in d.index]]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh([LABELS[m] for m in d.index], d.auc_pr_mean, xerr=d.auc_pr_std.fillna(0), color="#4C78A8", capsize=3)
    ax.set_xlabel("AUC-PR on test hosts (mean ± std over seeds)"); ax.set_title("Clean-graph detection (spam = positive)")
    ax.invert_yaxis(); fig.tight_layout(); fig.savefig(out / "fig1_clean_comparison.png", dpi=160); plt.close(fig)


def fig_attacks(summ, out, metric="auc_pr_mean"):
    s = summ.copy()
    m = s.cond.str.extract(r"^([a-z]+)_(\d+)$")
    s["kind"], s["pct"] = m[0], pd.to_numeric(m[1])
    kinds = sorted(s.kind.dropna().unique())
    if not kinds:
        return
    fig, axes = plt.subplots(1, len(kinds), figsize=(3.6 * len(kinds), 3.6), sharey=True, squeeze=False)
    for ax, k in zip(axes[0], kinds):
        for mod in LABELS:
            a = s[(s.model == mod) & (s.kind == k)].sort_values("pct")
            c = s[(s.model == mod) & (s.cond == "clean")]
            if a.empty or c.empty:
                continue
            ax.plot([0] + list(a.pct), [c[metric].iloc[0]] + list(a[metric]), marker="o", label=LABELS[mod])
        ax.set_title(k); ax.set_xlabel("injected hosts (% of nodes)")
    axes[0][0].set_ylabel("AUC-PR (frozen models)")
    axes[0][-1].legend(fontsize=7, loc="best")
    fig.suptitle("Robustness to link-farm attacks"); fig.tight_layout(); fig.savefig(out / "fig2_attack_degradation.png", dpi=160); plt.close(fig)


def fig_scaling(cost, out):
    d = cost[cost.stage == "scaling_pagerank"].copy()
    if d.empty:
        return
    d["edges"] = d.meta.map(lambda x: json.loads(x)["edges"])
    d = d.sort_values("edges")
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.5))
    ax[0].plot(d.edges / 1e6, d.seconds, marker="o"); ax[0].set_xlabel("edges (millions)"); ax[0].set_ylabel("seconds")
    ax[0].set_title("Spark PageRank runtime")
    ok = d[d.shuffle_write_bytes >= 0]
    ax[1].plot(ok.edges / 1e6, ok.shuffle_write_bytes / 1e9, marker="o", color="#E45756")
    ax[1].set_xlabel("edges (millions)"); ax[1].set_ylabel("shuffle write (GB)"); ax[1].set_title("Shuffle volume")
    fig.tight_layout(); fig.savefig(out / "fig3_scaling.png", dpi=160); plt.close(fig)


def fig_leakage(leak, out):
    g = leak.groupby("split").auc_pr.agg(["mean", "std"]).reindex(["random_split", "domain_grouped_split"])
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    ax.bar(["random split", "domain-grouped"], g["mean"], yerr=g["std"].fillna(0), color=["#E45756", "#4C78A8"], capsize=4)
    ax.set_ylabel("AUC-PR"); ax.set_title("Split leakage: same model, same data")
    fig.tight_layout(); fig.savefig(out / "fig4_split_leakage.png", dpi=160); plt.close(fig)


def main(res=C.RES):
    out = res / "figures"; out.mkdir(parents=True, exist_ok=True)
    for name, fn, f in [("summary.csv", lambda d: (fig_clean(d, out), fig_attacks(d, out)), None),
                        ("cost.csv", lambda d: fig_scaling(d, out), None),
                        ("leakage.csv", lambda d: fig_leakage(d, out), None)]:
        p = res / name
        if p.exists():
            fn(pd.read_csv(p)); print("made figures from", name)
        else:
            print("skip (missing):", name)
    print("figures in", out)


if __name__ == "__main__":
    main()
