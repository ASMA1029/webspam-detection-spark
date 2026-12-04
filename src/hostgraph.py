"""Reads the host graph file into a pandas edge table (src, dst). Runs on the driver (no Python Spark workers).

Supported layouts (auto-detected, or set HOSTGRAPH_FORMAT in config.py):
  adjacency : LAW ASCII graph. First line = number of nodes (optional); then line i lists the successors of
              node i, space separated; tokens may be 'dst' or 'dst:weight'  (e.g. 'dest:nlinks').
  edgelist  : one edge per line 'src dst [weight]' (optional single-token header line).
Detection: any ':' in the first data lines -> adjacency, otherwise edgelist.
"""
import gzip

import numpy as np
import pandas as pd


def _open(path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path, "rt")


def detect_format(path, probe=50):
    with _open(path) as f:
        for i, line in enumerate(f):
            if ":" in line:
                return "adjacency"
            if i >= probe:
                break
    return "edgelist"


def read_edges_pandas(path, fmt="auto"):
    fmt = detect_format(path) if fmt == "auto" else fmt
    src, dst = [], []
    with _open(path) as f:
        first = f.readline().split()
        has_header = len(first) == 1 and ":" not in first[0]
        lines = [] if has_header else [" ".join(first)]
        lines_iter = (l for l in f)
        if fmt == "adjacency":
            node = 0
            for line in (lines + list(lines_iter)):
                for tok in line.split():
                    src.append(node)
                    dst.append(int(tok.split(":")[0]))
                node += 1                                  # blank line = node without successors
        else:
            for line in (lines + list(lines_iter)):
                t = line.split()
                if len(t) >= 2:
                    src.append(int(t[0])); dst.append(int(t[1]))
    return pd.DataFrame({"src": np.asarray(src, dtype="int64"), "dst": np.asarray(dst, dtype="int64")})
