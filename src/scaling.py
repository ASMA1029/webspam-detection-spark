"""Step 7 (RQ4). Scaling experiment: the SAME Spark PageRank on web-like graphs of growing size.

Generates a synthetic power-law web graph entirely in Spark (no input files needed), optionally with
injected link farms, runs PageRank, and records wall-clock time and shuffle bytes for each size in
results/cost.csv (stage 'scaling_pagerank'). Use real Common Crawl samples too if you can download them;
this generator is the fallback that still demonstrates Spark handling volume.

Usage: python -m src.scaling --edges 1000000 5000000 20000000 --iters 10
Note: the largest sizes need a few GB of RAM; raise --mem (e.g. 12g) or stop where your machine stops.
"""
import argparse

from pyspark.sql import functions as F

from src.common import get_spark, stage
from src.rank_features import pagerank


def make_graph(spark, n_edges, avg_deg=10, skew=3.0, farm_frac=0.02, seed=0):
    """Power-law in-degree: dst = floor(n * u^skew) with u~U(0,1), so low ids are hubs.
    A fraction of nodes (farm_frac) form small cliques of 20 hosts, mimicking link farms."""
    n = max(1000, n_edges // avg_deg)
    base = (spark.range(n_edges)
            .select((F.col("id") % n).alias("src"),
                    F.floor(F.lit(n) * F.pow(F.rand(seed), F.lit(skew))).cast("long").alias("dst")))
    n_farm = int(n * farm_frac) // 20 * 20
    farm = (spark.range(n - n_farm, n).alias("a")
            .join(spark.range(n - n_farm, n).alias("b"),
                  (F.col("a.id") / 20).cast("long") == (F.col("b.id") / 20).cast("long"))
            .where(F.col("a.id") != F.col("b.id"))
            .select(F.col("a.id").alias("src"), F.col("b.id").alias("dst")))
    edges = base.union(farm).where(F.col("src") != F.col("dst")).dropDuplicates(["src", "dst"])
    return edges, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", type=int, nargs="+", default=[1_000_000, 5_000_000, 20_000_000])
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--mem", default=None, help="driver memory, e.g. 4g (default 6g or SPARK_DRIVER_MEMORY)")
    ap.add_argument("--partitions", type=int, default=64)
    a = ap.parse_args()
    spark = get_spark("scaling", mem=a.mem, partitions=a.partitions)
    for m in a.edges:
        edges, n = make_graph(spark, m)
        edges = edges.repartition(a.partitions).cache()
        real_m = edges.count()                                     # materialise the graph before timing
        with stage("scaling_pagerank", spark, nodes=n, edges=real_m, iters=a.iters):
            ranks = pagerank(spark, edges, n, iters=a.iters)
            top = ranks.orderBy(F.desc("rank")).limit(3).collect()   # force full evaluation
        print(f"{real_m:,} edges, {n:,} nodes; top hub rank {top[0]['rank']:.2e}")
        edges.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
