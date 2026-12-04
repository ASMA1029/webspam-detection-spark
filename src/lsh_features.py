"""Spark feature engine, part 2: near-duplicate-outlink features from MinHash/LSH (no labels used => no leakage).

For every host with >= 2 outlinks:
  dup_outset        number of hosts with EXACTLY the same outlink set (SHA-256 of the sorted set; Spark SQL window)
  lsh_bucket_max    over the MinHash tables, the largest number of OTHER hosts sharing a bucket (near-duplicates)
  lsh_bucket_mean   the same, averaged over the tables
Link farms are made of hosts with (near-)identical outlink sets, so these features expose them directly.
No Python UDFs are used (CountVectorizer + MinHashLSH are JVM-only), and no pairwise self-join is needed
(bucket counts are window aggregates), so it scales linearly.

Usage: python -m src.lsh_features            -> data/processed/lsh.parquet (clean graph)
(attack graphs get their own lsh.parquet from src.attacks)
"""
import argparse

import pandas as pd
from pyspark.ml.feature import CountVectorizer, MinHashLSH
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from src import config as C
from src.common import get_spark, stage


def compute(spark, edges_path, n_nodes, out_path, tables=5, min_outdeg=2):
    edges = spark.read.parquet(str(edges_path)).select("src", "dst").distinct()
    outl = (edges.groupBy("src")
                 .agg(F.sort_array(F.collect_set("dst")).alias("outs"))
                 .where(F.size("outs") >= min_outdeg)
                 .withColumn("outs_s", F.col("outs").cast("array<string>")))
    # 1) exact duplicates of the outlink set
    outl = outl.withColumn("sig", F.sha2(F.concat_ws(",", F.col("outs_s")), 256))
    outl = outl.withColumn("dup_outset", F.count("*").over(Window.partitionBy("sig")))
    # 2) near duplicates via MinHash buckets (binary bag-of-outlinks vectors, built in the JVM)
    cv = CountVectorizer(inputCol="outs_s", outputCol="features", vocabSize=int(n_nodes), minDF=1.0, binary=True)
    vec = cv.fit(outl).transform(outl)
    mh = MinHashLSH(inputCol="features", outputCol="hashes", numHashTables=tables, seed=0).fit(vec)
    hashed = mh.transform(vec)
    for t in range(tables):
        hashed = hashed.withColumn(f"h{t}", vector_to_array(F.col("hashes")[t])[0])
    for t in range(tables):
        hashed = hashed.withColumn(f"c{t}", F.count("*").over(Window.partitionBy(f"h{t}")) - 1)
    cs = [F.col(f"c{t}") for t in range(tables)]
    res = hashed.select(F.col("src").alias("id"), "dup_outset",
                        F.greatest(*cs).alias("lsh_bucket_max"),
                        (sum(cs[1:], cs[0]) / tables).alias("lsh_bucket_mean"))
    pdf = res.toPandas().sort_values("id")
    pdf.to_parquet(out_path, index=False)
    return pdf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", type=int, default=5)
    a = ap.parse_args()
    spark = get_spark("lsh_features")
    n = len(pd.read_parquet(C.PROC / "nodes.parquet"))
    with stage("lsh_features", spark, nodes=n, tables=a.tables):
        pdf = compute(spark, C.PROC / "edges.parquet", n, C.PROC / "lsh.parquet", a.tables)
    print(f"{len(pdf):,} hosts with >=2 outlinks; hosts with a duplicate outlink set: {(pdf.dup_outset > 1).sum():,}")
    spark.stop()


if __name__ == "__main__":
    main()
