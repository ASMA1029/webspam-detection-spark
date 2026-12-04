"""Shared feature builder so every model sees exactly the same inputs."""
import numpy as np
import pandas as pd

from src import config as C

EPS = 1e-12


def condition_dir(cond, seed):
    if cond == "clean":
        return C.PROC
    if cond.startswith("aug-"):                       # attacked TRAIN hosts, used only for augmentation
        return C.AUG_DIR / f"{cond[4:]}_s{seed}"
    return C.ATTACK_DIR / f"{cond}_s{seed}"


def rank_path(cond, seed):
    return (C.PROC / "rank" if cond == "clean" else condition_dir(cond, seed) / "rank") / f"rank_s{seed}.parquet"


def lsh_path(cond, seed):
    return condition_dir(cond, seed) / "lsh.parquet"


def edges_path(cond, seed):
    return condition_dir(cond, seed) / "edges.parquet"


def _scan(base, seed):
    out = []
    if base.exists():
        for d in sorted(base.iterdir()):
            if d.name.endswith(f"_s{seed}") and (d / "rank" / f"rank_s{seed}.parquet").exists():
                out.append(d.name[: -len(f"_s{seed}")])
    return out


def list_conditions(seed):
    conds = ["clean"] if rank_path("clean", seed).exists() else []
    return conds + _scan(C.ATTACK_DIR, seed)


def list_aug_conditions(seed):
    return ["aug-" + n for n in _scan(C.AUG_DIR, seed)]


def load_nodes():
    return pd.read_parquet(C.PROC / "nodes.parquet")


def build_X(cond, seed, use_rank, use_lsh=False):
    """Feature frame indexed by host id (0..N_total-1; injected farm hosts have ids >= N_original)."""
    r = pd.read_parquet(rank_path(cond, seed)).set_index("id").sort_index()
    n = len(r)
    cols = {"log_indeg": np.log1p(r.indeg), "log_outdeg": np.log1p(r.outdeg)}
    if use_rank:
        cols["log_pagerank"] = np.log10(r.pagerank * n + EPS)            # relative to uniform 1/n
        cols["log_trustrank"] = np.log10(r.trustrank * n + EPS)
        cols["log_pr_over_trust"] = np.log10(r.pagerank + EPS) - np.log10(r.trustrank + EPS)
    X = pd.DataFrame(cols, index=r.index)
    fp = C.PROC / "features.parquet"
    if fp.exists():                                                       # dataset features: static, not recomputed
        F = pd.read_parquet(fp).set_index("id").reindex(X.index)
        X = pd.concat([F, X], axis=1)
    if use_lsh:                                                           # MinHash/LSH near-duplicate features (Spark)
        lp = lsh_path(cond, seed)
        if not lp.exists():
            raise FileNotFoundError(f"missing {lp}; run python -m src.lsh_features (clean) or src.attacks")
        L = pd.read_parquet(lp).set_index("id").reindex(X.index).fillna(0)
        X["log_dup_outset"] = np.log1p(L.dup_outset)
        X["log_lsh_bucket_max"] = np.log1p(L.lsh_bucket_max)
        X["log_lsh_bucket_mean"] = np.log1p(L.lsh_bucket_mean)
    return X
