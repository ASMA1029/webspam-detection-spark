"""Step 6. Second BDA technique: MinHash/LSH on host outlink sets (+ optional FP-growth), in Spark MLlib.

Finds groups of hosts with near-identical outlink sets (typical of link farms) and reports whether such
groups are enriched in spam. Run once on a sample; cost and usefulness are reported either way.
Usage: python -m src.minhash_lsh --sample 20000 --jaccard_dist 0.3 [--fpgrowth]
Output: results/minhash_summary.json, results/minhash_pairs.parquet
"""
import argparse
import json

import pandas as pd
from pyspark.ml.feature import MinHashLSH
from pyspark.ml.fpm import FPGrowth
from pyspark.ml.linalg import SparseVector, VectorUDT
from pyspark.sql import functions as F
from pyspark.sql import types as T

from src import config as C
from src.common import get_spark, stage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=20000)
    ap.add_argument("--min_outdeg", type=int, default=3)
    ap.add_argument("--jaccard_dist", type=float, default=0.3)
    ap.add_argument("--tables", type=int, default=5)
    ap.add_argument("--fpgrowth", action="store_true")
    a = ap.parse_args()
    spark = get_spark("minhash")
    edges = spark.read.parquet(str(C.PROC / "edges.parquet"))
    nodes = spark.read.parquet(str(C.PROC / "nodes.parquet")).select("id", "label")
    n = nodes.count()

    outl = (edges.groupBy("src").agg(F.collect_set("dst").alias("outs"))
                 .where(F.size("outs") >= a.min_outdeg))
    outl = outl.orderBy(F.rand(0)).limit(a.sample).cache()          # random sample of hosts
    to_vec = F.udf(lambda xs: SparseVector(n, sorted(set(xs)), [1.0] * len(set(xs))), VectorUDT())
    df = outl.select(F.col("src").alias("id"), to_vec("outs").alias("features")).cache()

    with stage("minhash_lsh", spark, sample=a.sample, tables=a.tables, dist=a.jaccard_dist):
        model = MinHashLSH(inputCol="features", outputCol="hashes", numHashTables=a.tables, seed=0).fit(df)
        pairs = (model.approxSimilarityJoin(df, df, a.jaccard_dist, distCol="jdist")
                      .where(F.col("datasetA.id") < F.col("datasetB.id"))
                      .select(F.col("datasetA.id").alias("a"), F.col("datasetB.id").alias("b"), "jdist")
                      .cache())
        n_pairs = pairs.count()

    lab = nodes.withColumnRenamed("label", "la")
    lb = nodes.withColumnRenamed("label", "lb").withColumnRenamed("id", "idb")
    lp = (pairs.join(lab, pairs.a == lab.id).join(lb, pairs.b == lb.idb)
               .where(F.col("la").isNotNull() & F.col("lb").isNotNull()))
    stats = lp.agg(F.count("*").alias("labeled_pairs"),
                   F.sum(((F.col("la") == 1) & (F.col("lb") == 1)).cast("int")).alias("spam_spam"),
                   F.sum(((F.col("la") == 0) & (F.col("lb") == 0)).cast("int")).alias("good_good"),
                   F.sum((F.col("la") != F.col("lb")).cast("int")).alias("mixed")).first().asDict()
    base_spam = nodes.where(F.col("label").isNotNull()).agg(F.avg("label")).first()[0]
    summary = {"hosts_sampled": a.sample, "min_outdeg": a.min_outdeg, "jaccard_dist": a.jaccard_dist,
               "near_duplicate_pairs": n_pairs, "labeled_pair_stats": stats,
               "spam_share_among_labeled_hosts": base_spam}
    pairs.toPandas().to_parquet(C.RES / "minhash_pairs.parquet", index=False)

    if a.fpgrowth:
        with stage("fpgrowth", spark, sample=a.sample):
            fp = FPGrowth(itemsCol="outs", minSupport=0.002, minConfidence=0.5).fit(
                outl.select(F.col("outs").cast(T.ArrayType(T.StringType())).alias("outs")))
            freq = fp.freqItemsets.where(F.size("items") >= 2)
            summary["fpgrowth_frequent_itemsets_size>=2"] = freq.count()
    C.RES.mkdir(exist_ok=True)
    json.dump(summary, open(C.RES / "minhash_summary.json", "w"), indent=2, default=float)
    print(json.dumps(summary, indent=2, default=float))
    spark.stop()


if __name__ == "__main__":
    main()
