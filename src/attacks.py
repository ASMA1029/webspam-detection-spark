"""Step 3. Link-farm attack generator (adapted from the farm designs in [3]).

Boosting attacks add NEW farm hosts that link to target hosts. Targets are spam hosts from the TEST split, plus an equal number of NONSPAM hosts of the same split (matched control)
(simulating spammers who try to look important). Camouflage adds no hosts: target spam hosts add
outlinks to reputable (train, nonspam, high in-degree) hosts.
Attack size = injected hosts as % of all nodes. Models stay frozen; only graph-derived features
(PageRank, TrustRank, degrees) are recomputed on the attacked graph.

Note: augmentation graphs (--for_training) use the same held-out TrustRank seed folds as the clean training graph, because their
targets include TRAIN nonspam hosts, which are TrustRank seeds. Test-attack graphs score only val/test hosts, so all seeds are used.
Usage: python -m src.attacks --types star clique --pcts 5 --seeds 0
       python -m src.attacks --for_training --types star clique --pcts 5 --seeds 0   (training-time augmentation graphs)
Output: data/processed/attacks/<type>_<pct>_s<seed>/{edges.parquet, meta.json, rank/rank_s<seed>.parquet}
"""
import argparse
import json

import numpy as np
import pandas as pd

from src import config as C


def _star(f, t):
    return [(f, np.full_like(f, t)), (np.full_like(f, t), f)]


def _clique_chunks(f, t, G):
    out = []
    for i in range(0, len(f), G):
        g = f[i:i + G]
        if len(g) > 1:
            a, b = np.meshgrid(g, g)
            m = a != b
            out.append((a[m], b[m]))
        out.append((g, np.full_like(g, t)))
    return out


def _bipartite_chunks(f, t, G):
    out = []
    for i in range(0, len(f), G):
        g = f[i:i + G]
        h = len(g) // 2
        if h == 0:
            out.append((g, np.full_like(g, t)))
            continue
        A, B = g[:h], g[h:]
        a, b = np.meshgrid(A, B)
        out += [(a.ravel(), b.ravel()), (b.ravel(), a.ravel()), (B, np.full_like(B, t))]
    return out


def farm_edges(kind, f, t, G=C.CLIQUE_GROUP):
    if kind == "star":
        parts = _star(f, t)
    elif kind == "clique":
        parts = _clique_chunks(f, t, G)
    elif kind == "bipartite":
        parts = _bipartite_chunks(f, t, G)
    elif kind == "mixed":
        k = max(1, len(f) // 3)
        parts = _star(f[:k], t) + _clique_chunks(f[k:2 * k], t, G) + _bipartite_chunks(f[2 * k:], t, G)
    else:
        raise ValueError(kind)
    return parts


def make_attack(edges, nodes, kind, pct, seed, target_split="test"):
    """edges: DataFrame(src,dst); nodes: nodes.parquet frame. Returns (new_edges_df, meta)."""
    rng = np.random.RandomState(1000 + seed)
    N = len(nodes)
    n_farm = int(round(N * pct / 100.0))
    split = nodes[f"split_{seed}"]
    test_spam = nodes.id[(split == target_split) & (nodes.label == 1)].values
    targets = rng.choice(test_spam, max(1, int(round(C.TARGET_FRAC * len(test_spam)))), replace=False)
    ben_pool = nodes.id[(split == target_split) & (nodes.label == 0)].values
    benign = rng.choice(ben_pool, min(len(ben_pool), int(round(C.BENIGN_RATIO * len(targets)))), replace=False)
    all_targets = np.concatenate([targets, benign]).astype("int64")      # spam AND matched nonspam hosts are attacked
    srcs, dsts = [], []
    if kind == "camouflage":
        indeg = edges.groupby("dst").size()
        good_train = nodes.id[(split == "train") & (nodes.label == 0)].values
        pool = indeg.reindex(good_train).fillna(0).sort_values(ascending=False).index.values[:1000]
        k = max(1, n_farm // len(all_targets))           # same edge budget as farm attacks
        for t in all_targets:
            d = rng.choice(pool, min(k, len(pool)), replace=False)
            srcs.append(np.full(len(d), t)); dsts.append(d)
        injected = 0
    else:
        per = max(1, n_farm // len(all_targets))
        nxt = N
        for t in all_targets:
            f = np.arange(nxt, nxt + per, dtype="int64"); nxt += per
            for s_, d_ in farm_edges(kind, f, int(t)):
                srcs.append(s_); dsts.append(d_)
        injected = nxt - N
    new = pd.DataFrame({"src": np.concatenate(srcs).astype("int64"),
                        "dst": np.concatenate(dsts).astype("int64")})
    out = pd.concat([edges[["src", "dst"]], new], ignore_index=True).drop_duplicates()
    meta = {"kind": kind, "pct": pct, "seed": seed, "target_split": target_split, "injected_hosts": int(injected),
            "injected_edges": int(len(new)), "targets": [int(x) for x in targets], "benign_targets": [int(x) for x in benign]}
    return out, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--types", nargs="+", default=C.ATTACK_TYPES)
    ap.add_argument("--pcts", nargs="+", type=int, default=C.ATTACK_PCTS)
    ap.add_argument("--seeds", nargs="+", type=int, default=C.ATTACK_SEEDS)
    ap.add_argument("--for_training", action="store_true", help="attack TRAIN spam hosts, write to data/processed/aug (augmentation)")
    ap.add_argument("--no_lsh", action="store_true", help="skip LSH features on the attacked graph")
    a = ap.parse_args()
    from src.common import get_spark, stage
    from src.rank_features import compute
    from src.lsh_features import compute as lsh_compute
    base = C.AUG_DIR if a.for_training else C.ATTACK_DIR
    tsplit = "train" if a.for_training else "test"
    spark = get_spark("attacks")
    edges = pd.read_parquet(C.PROC / "edges.parquet")
    nodes = pd.read_parquet(C.PROC / "nodes.parquet")
    for s in a.seeds:
        for kind in a.types:
            for pct in a.pcts:
                d = base / f"{kind}_{pct}_s{s}"
                if (d / "rank" / f"rank_s{s}.parquet").exists() and (a.no_lsh or (d / "lsh.parquet").exists()):
                    continue                                   # resume support
                d.mkdir(parents=True, exist_ok=True)
                with stage("attack_generate", None, kind=kind, pct=pct, seed=s):
                    e, meta = make_attack(edges, nodes, kind, pct, s, tsplit)
                    e.to_parquet(d / "edges.parquet", index=False)
                    json.dump(meta, open(d / "meta.json", "w"))
                with stage("attack_rank_features", spark, kind=kind, pct=pct, seed=s):
                    compute(spark, d / "edges.parquet", C.PROC / "nodes.parquet", d / "rank", [s], eval_only=not a.for_training)
                if not a.no_lsh:
                    with stage("attack_lsh_features", spark, kind=kind, pct=pct, seed=s):
                        lsh_compute(spark, d / "edges.parquet", len(nodes) + meta["injected_hosts"], d / "lsh.parquet")
    spark.stop()


if __name__ == "__main__":
    main()
