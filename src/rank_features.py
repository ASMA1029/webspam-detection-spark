"""Step 2. Graph features in PySpark: PageRank, in/out degree, TrustRank (pure DataFrame code,
no GraphFrames/GraphX needed).

TrustRank leakage control:
  * seeds = nonspam hosts in the TRAIN split of the given seed only
  * train hosts are split into K folds; a train host in fold f is scored with TrustRank computed
    from seeds NOT in fold f (held-out seeds). A seed host always has scoring fold = seed fold, so it never boosts itself.
  * val/test/unlabeled/injected hosts are scored with all train seeds.

Usage:
  python -m src.rank_features                                  # clean graph -> data/processed/rank/
  python -m src.rank_features --edges data/processed/attacks/star_5_s0/edges.parquet \
        --out data/processed/attacks/star_5_s0/rank --seeds 0
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pyspark.sql import functions as F

from src import config as C
from src.common import get_spark, stage
from src.splits import assign_folds


def to_spark(spark, pdf, name):
    """pandas -> Spark via a Parquet file under data/processed/_tmp (no PySpark parallelize temp files)."""
    import uuid
    d = C.PROC / "_tmp"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}_{uuid.uuid4().hex[:8]}.parquet"
    pdf.to_parquet(p, index=False)
    return spark.read.parquet(str(p))


def pagerank(spark, edges, n, teleport=None, d=C.DAMPING, iters=C.PR_ITERS):
    """Power iteration with DataFrames. teleport: DataFrame(id, v) summing to 1, or None (uniform).
    Dangling mass is sent back through the teleport vector."""
    nodes = spark.range(n)
    outdeg = edges.groupBy("src").agg(F.count("*").alias("deg"))
    e = edges.join(outdeg, "src").select("src", "dst", "deg").cache()
    if teleport is None:
        v = nodes.withColumn("v", F.lit(1.0 / n))
    else:
        v = nodes.join(teleport, "id", "left").fillna(0.0, ["v"])
    v = v.cache()
    dangling_ids = nodes.join(outdeg, nodes.id == outdeg.src, "left_anti").select("id").cache()
    ranks = v.select("id", F.col("v").alias("rank")).localCheckpoint()
    for _ in range(iters):
        contrib = (e.join(ranks, e.src == ranks.id)
                    .groupBy("dst").agg(F.sum(F.col("rank") / F.col("deg")).alias("c"))
                    .withColumnRenamed("dst", "id"))
        dang = ranks.join(dangling_ids, "id").agg(F.sum("rank")).first()[0] or 0.0
        new = (v.join(contrib, "id", "left")
                .select("id", ((1 - d) * F.col("v") +
                               d * (F.coalesce(F.col("c"), F.lit(0.0)) + F.lit(dang) * F.col("v"))).alias("rank")))
        ranks = new.localCheckpoint()
    e.unpersist(); v.unpersist(); dangling_ids.unpersist()
    return ranks


def compute(spark, edges_path, nodes_path, out_dir, seeds, eval_only=False):
    """eval_only=True (attacked graphs): skip held-out folds, every host gets TrustRank from all train seeds.
    Only val/test hosts are scored on attacked graphs, and those use all seeds anyway."""
    edges = spark.read.parquet(str(edges_path)).select("src", "dst").repartition(16).cache()
    nodes_pd = pd.read_parquet(nodes_path)
    mx = edges.agg(F.max("src").alias("a"), F.max("dst").alias("b")).first()
    n = int(max(len(nodes_pd), mx["a"] + 1, mx["b"] + 1))   # attacked graphs have extra (farm) hosts
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    with stage("pagerank", spark, n=n):
        pr = pagerank(spark, edges, n).withColumnRenamed("rank", "pagerank")
        indeg = edges.groupBy("dst").agg(F.count("*").alias("indeg")).withColumnRenamed("dst", "id")
        outdeg = edges.groupBy("src").agg(F.count("*").alias("outdeg")).withColumnRenamed("src", "id")
        base = (pr.join(indeg, "id", "left").join(outdeg, "id", "left")
                  .fillna(0, ["indeg", "outdeg"]).localCheckpoint())

    for s in seeds:
        with stage("trustrank", spark, seed=s, n=n):
            split = nodes_pd[f"split_{s}"].values
            good_train = nodes_pd.loc[(split == "train") & (nodes_pd.label == 0), "id"].values
            train_ids = nodes_pd.loc[split == "train", "id"].values
            fold_of_seed, fold_of_train_d = assign_folds(good_train, train_ids, C.TRUST_FOLDS, s)
            fold_of_train = pd.DataFrame({"id": list(fold_of_train_d.keys()), "fold": list(fold_of_train_d.values())})

            def trust(seed_ids):
                tele = to_spark(spark, pd.DataFrame({"id": np.asarray(seed_ids, dtype="int64"),
                                                     "v": 1.0 / len(seed_ids)}), "tele")
                return pagerank(spark, edges, n, teleport=tele)

            tr_full = trust(good_train).withColumnRenamed("rank", "tr_full")
            res = base.join(tr_full, "id", "left")
            fold_of_train["id"] = fold_of_train["id"].astype("int64")
            res = res.join(to_spark(spark, fold_of_train, "folds"), "id", "left")
            tr_col = F.col("tr_full")
            for f in ([] if eval_only else range(C.TRUST_FOLDS)):
                seeds_f = np.array([i for i in good_train if fold_of_seed[i] != f], dtype="int64")
                tr_f = trust(seeds_f).withColumnRenamed("rank", f"tr_ex{f}")
                res = res.join(tr_f, "id", "left")
                tr_col = F.when(F.col("fold") == f, F.col(f"tr_ex{f}")).otherwise(tr_col)
            res = res.select("id", "pagerank", "indeg", "outdeg", tr_col.alias("trustrank"))
            res.toPandas().sort_values("id").to_parquet(out_dir / f"rank_s{s}.parquet", index=False)
    edges.unpersist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", default=str(C.PROC / "edges.parquet"))
    ap.add_argument("--nodes", default=str(C.PROC / "nodes.parquet"))
    ap.add_argument("--out", default=str(C.PROC / "rank"))
    ap.add_argument("--seeds", type=int, nargs="+", default=C.SEEDS)
    a = ap.parse_args()
    spark = get_spark("rank_features")
    compute(spark, a.edges, a.nodes, a.out, a.seeds)
    spark.stop()


if __name__ == "__main__":
    main()
