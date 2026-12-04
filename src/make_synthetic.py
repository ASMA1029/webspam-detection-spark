"""Writes a small fake dataset in the WEBSPAM-UK2007 raw-file format so you can smoke-test the whole
pipeline (ETL -> ranks -> attacks -> models) in minutes before touching the real data.
Usage: python -m src.make_synthetic --hosts 3000   (writes into data/raw/ - move real files in later!)"""
import argparse
import gzip
import sys

import numpy as np

from src import config as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hosts", type=int, default=3000)
    ap.add_argument("--overwrite", action="store_true", help="DANGER: replaces files in data/raw, including REAL data")
    a = ap.parse_args()
    targets = [C.HOSTGRAPH_FILE, C.HOSTNAMES_FILE, C.FEATURE_FILES[0]] + [p for _, p in C.LABEL_FILES]
    existing = [p.name for p in targets if p.exists()]
    if existing and not a.overwrite:
        print("REFUSING to run: these files already exist in data/raw and would be overwritten:\n  " + "\n  ".join(existing))
        print("If data/raw holds the REAL dataset, do not use this script. (Add --overwrite only for a throwaway copy.)")
        sys.exit(1)
    rng = np.random.RandomState(0)
    n = a.hosts
    spam = rng.rand(n) < 0.08
    ids = np.arange(1, n + 1) * 3                                  # sparse original ids, like the real files
    edges = set()
    for i in range(n):
        for _ in range(rng.randint(1, 12)):
            j = rng.choice(np.where(spam == spam[i])[0]) if (spam[i] and rng.rand() < .7) else rng.randint(n)
            if i != j:
                edges.add((i, j))
    C.RAW.mkdir(parents=True, exist_ok=True)
    with gzip.open(C.HOSTGRAPH_FILE, "wt") as f:
        f.write(f"{n}\n")
        for i, j in sorted(edges):
            f.write(f"{ids[i]} {ids[j]} 1\n")
    with open(C.HOSTNAMES_FILE, "w") as f:
        for i in range(n):
            f.write(f"{ids[i]} www{i}.site{i // 3}.co.uk\n")           # 3 hosts per domain
    fs = [open(p, "w") for _, p in C.LABEL_FILES]
    for i in range(n):
        if rng.rand() < 0.6:
            lab = "spam" if spam[i] else ("undecided" if rng.rand() < .05 else "nonspam")
            fs[(i // 3) % 2].write(f"{ids[i]} {lab} 0.0 j1:N\n")
    for f in fs:
        f.close()
    opener = gzip.open if str(C.FEATURE_FILES[0]).endswith(".gz") else open
    with opener(C.FEATURE_FILES[0], "wt") as f:
        f.write("hostid,f_a,f_b,f_c\n")
        for i in range(n):
            f.write(f"{ids[i]},{rng.randn() + 1.0 * spam[i]:.4f},{rng.rand():.4f},{rng.randn():.4f}\n")
    print(f"wrote synthetic data: {n} hosts, {len(edges)} edges -> {C.RAW}")


if __name__ == "__main__":
    main()
