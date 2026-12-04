"""Step 1. Raw WEBSPAM-UK2007 -> Parquet (PySpark).

Outputs in data/processed/:
  edges.parquet     (src, dst)          dense ids, deduplicated, no self loops
  nodes.parquet     (id, host_id, label, split_0..split_4)
                    label: 1 spam, 0 nonspam, null = unlabeled/undecided
                    split_k: train/val/test for labeled hosts, null otherwise
  features.parquet  (id, <numeric features>)   from the dataset's feature CSVs, if present
  stats.json
Usage: python -m src.etl
"""
import json

import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from src import config as C
from src.common import get_spark, stage
from src.hostgraph import read_edges_pandas
from src.splits import domain_group, make_splits


def read_edges(spark):
    """Graph is parsed on the driver (small file), then handed to Spark; all cleaning/joins below run in Spark."""
    pdf = read_edges_pandas(C.HOSTGRAPH_FILE, C.HOSTGRAPH_FORMAT)
    print(f"read {len(pdf):,} raw edges from {C.HOSTGRAPH_FILE.name}")
    return spark.createDataFrame(pdf)


def read_labels(spark):
    """Reads SET1 + SET2 label files. Undecided hosts are dropped. official_set keeps the Challenge split."""
    dfs = []
    for name, path in C.LABEL_FILES:
        if not path.exists():
            continue
        raw = spark.read.text(str(path))
        parts = F.split(F.trim(F.col("value")), r"\s+")
        df = raw.select(parts.alias("p")).where(F.size("p") >= 2)
        dfs.append(df.select(F.col("p")[0].cast("long").alias("host_id"), F.lower(F.col("p")[1]).alias("lab"),
                             F.lit(name).alias("official_set")).dropna())
    df = dfs[0]
    for d in dfs[1:]:
        df = df.union(d)
    return (df.where(F.col("lab").isin("spam", "nonspam", "normal"))
              .select("host_id", (F.col("lab") == "spam").cast("int").alias("label"), "official_set")
              .dropDuplicates(["host_id"]))


def main():
    C.PROC.mkdir(parents=True, exist_ok=True)
    spark = get_spark("etl")
    with stage("etl_read_clean", spark):
        edges = read_edges(spark)
        labels = read_labels(spark)
        # one directed edge table: dedupe, drop self loops
        edges = edges.where(F.col("src") != F.col("dst")).dropDuplicates(["src", "dst"])
        hosts = edges.select(F.col("src").alias("host_id")).union(edges.select(F.col("dst").alias("host_id"))) \
                     .union(labels.select("host_id")).distinct()
        # dense ids 0..N-1 via a Spark window (no Python workers)
        idmap = (hosts.withColumn("id", (F.row_number().over(Window.orderBy("host_id")) - 1).cast("long"))
                      .select("host_id", "id").cache())
        e = (edges.join(idmap.withColumnRenamed("host_id", "s").withColumnRenamed("id", "src_i"),
                        edges.src == F.col("s"))
                  .join(idmap.withColumnRenamed("host_id", "d").withColumnRenamed("id", "dst_i"),
                        F.col("dst") == F.col("d"))
                  .select(F.col("src_i").alias("src"), F.col("dst_i").alias("dst")))
        e.write.mode("overwrite").parquet(str(C.PROC / "edges.parquet"))
        nodes = idmap.join(labels, "host_id", "left")
        nodes_pd = nodes.orderBy("id").toPandas().reset_index(drop=True)
        names = pd.read_csv(C.HOSTNAMES_FILE, sep=" ", header=None, names=["host_id", "hostname"],
                            dtype={"host_id": "int64", "hostname": str})
        nodes_pd = nodes_pd.merge(names, on="host_id", how="left")
        nodes_pd["group"] = nodes_pd.hostname.fillna("h" + nodes_pd.host_id.astype(str)).map(domain_group)

    nodes_pd = make_splits(nodes_pd, C.SEEDS)
    nodes_pd.to_parquet(C.PROC / "nodes.parquet", index=False)

    # optional dataset-provided features (kept as numeric columns)
    feats = None
    for fp in C.FEATURE_FILES:
        if fp.exists():
            df = pd.read_csv(fp)
            if str(df.columns[0]).strip().isdigit():            # no header row: re-read and name columns
                df = pd.read_csv(fp, header=None)
                df.columns = ["hostid"] + [f"c{i}" for i in range(1, df.shape[1])]
            print(f"features: {fp.name}: {df.shape[1]} columns, first columns {list(df.columns[:4])}")
            key = df.columns[0]
            df = df.rename(columns={key: "host_id"})
            df = df.select_dtypes(include=[np.number]).copy()
            tag = "link" if "link" in fp.name else ("cont" if "content" in fp.name else ("obv" if "obvious" in fp.name else fp.name[:4]))
            df = df.rename(columns={c: f"f_{tag}_{c}" for c in df.columns if c != "host_id"})
            feats = df if feats is None else feats.merge(df, on="host_id", how="outer")
    if feats is not None:
        feats = nodes_pd[["host_id", "id"]].merge(feats, on="host_id", how="left").drop(columns="host_id")
        feats.to_parquet(C.PROC / "features.parquet", index=False)
    else:
        print("No feature CSVs found: models will use graph features only.")

    n_edges = e.count()
    lab = nodes_pd.label
    stats = {"hosts": int(len(nodes_pd)), "edges": int(n_edges),
             "labeled": int(lab.notna().sum()), "spam": int((lab == 1).sum()),
             "nonspam": int((lab == 0).sum()),
             "n_features": 0 if feats is None else int(feats.shape[1] - 1)}
    json.dump(stats, open(C.PROC / "stats.json", "w"), indent=2)
    print(stats)
    spark.stop()


if __name__ == "__main__":
    main()
