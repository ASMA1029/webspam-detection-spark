"""Spark session, stage timing and shuffle-byte measurement (feeds the cost table, RQ4)."""
import csv
import json
import time
import urllib.request
from contextlib import contextmanager

from src import config as C


def get_spark(app="webspam", mem=None, partitions=16):
    import os
    import sys
    # Windows: make Spark workers use THIS Python (avoids "Python worker failed to connect back")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    if os.name == "nt" and "HADOOP_HOME" not in os.environ and os.path.exists(r"C:\hadoop\bin\winutils.exe"):
        os.environ["HADOOP_HOME"] = r"C:\hadoop"
        os.environ["PATH"] += r";C:\hadoop\bin"
    from pyspark.sql import SparkSession
    mem = mem or os.environ.get("SPARK_DRIVER_MEMORY", "6g")      # leave RAM for Python and Windows
    tmp = C.ROOT / "spark_tmp"                      # avoid %TEMP%, which cleaners can wipe mid-run
    tmp.mkdir(exist_ok=True)
    spark = (SparkSession.builder.master("local[*]").appName(app)
             .config("spark.driver.memory", mem)
             .config("spark.local.dir", str(tmp))
             .config("spark.driver.host", "127.0.0.1")            # local mode: never use the LAN/VPN IP, which can change mid-run
             .config("spark.driver.bindAddress", "127.0.0.1")
             .config("spark.sql.ansi.enabled", "false")
             .config("spark.ui.retainedStages", "3000")       # bounded driver memory; shuffle totals are accumulated in shuffle_bytes()
             .config("spark.ui.retainedJobs", "3000")
             .config("spark.sql.shuffle.partitions", str(partitions))
             .config("spark.sql.execution.arrow.pyspark.enabled", "true")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    return spark


_SEEN = {}          # (stageId, attemptId) -> shuffle write bytes, accumulated so old stages dropped by the UI still count


def shuffle_bytes(spark):
    """Total shuffle write bytes of all stages seen so far, from the Spark UI REST API (accumulated across calls)."""
    for _ in range(2):
        try:
            sc = spark.sparkContext
            url = f"{sc.uiWebUrl}/api/v1/applications/{sc.applicationId}/stages"
            for st in json.load(urllib.request.urlopen(url, timeout=5)):
                key = (st["stageId"], st.get("attemptId", 0))
                _SEEN[key] = max(_SEEN.get(key, 0), st.get("shuffleWriteBytes", 0))
            return sum(_SEEN.values())
        except Exception:
            time.sleep(1)
    return -1


@contextmanager
def stage(name, spark=None, **meta):
    """Time a pipeline stage and append it to results/cost.csv."""
    C.RES.mkdir(parents=True, exist_ok=True)
    s0 = shuffle_bytes(spark) if spark is not None else -1
    if spark is not None:
        spark.sparkContext.setJobDescription(name)       # readable names in the Spark UI
    t0 = time.time()
    yield
    secs = time.time() - t0
    s1 = shuffle_bytes(spark) if spark is not None else -1
    shuf = (s1 - s0) if (s0 >= 0 and s1 >= 0) else -1
    path = C.RES / "cost.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["stage", "seconds", "shuffle_write_bytes", "meta"])
        w.writerow([name, round(secs, 2), shuf, json.dumps(meta)])
    print(f"[stage] {name}: {secs:.1f}s shuffle={shuf}B {meta}")
