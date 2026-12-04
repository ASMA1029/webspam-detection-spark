"""Train/val/test splits (no Spark needed, so they can be unit-tested)."""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from src import config as C


def domain_group(name):
    """Third-level domain, as used by the dataset authors for their SET1/SET2 partition."""
    h = str(name).split(":")[0].lower().strip(".")
    return ".".join(h.split(".")[-3:])


def make_splits(nodes_pd, seeds):
    """Domain-GROUPED stratified splits (60/20/20). Hosts of the same third-level domain are near-duplicates
    in content and links, so they must never be split across train and test (that would inflate every score)."""
    lab = nodes_pd[nodes_pd.label.notna()]
    for s in seeds:
        sgkf = StratifiedGroupKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=s)
        fold = np.full(len(lab), -1)
        for k, (_, te) in enumerate(sgkf.split(lab, lab.label.astype(int), groups=lab.group)):
            fold[te] = k
        col = np.full(len(nodes_pd), None, dtype=object)
        col[lab.index.values] = np.where(fold == 0, "test", np.where(fold == 1, "val", "train"))
        nodes_pd[f"split_{s}"] = col
    return nodes_pd


def assign_folds(good_train_ids, train_ids, k, seed):
    """Fold of every TRAIN host for held-out-seed TrustRank.
    A nonspam train host (a seed) MUST be scored with a seed set that excludes it, so its scoring fold equals its
    seed fold; other train hosts (spam) get a random fold. Returns (seed_fold: dict id->fold, train_fold: dict id->fold)."""
    rng = np.random.RandomState(seed)
    seed_fold = dict(zip(good_train_ids, rng.randint(0, k, len(good_train_ids))))
    train_fold = {}
    for h, f in zip(train_ids, rng.randint(0, k, len(train_ids))):
        train_fold[h] = seed_fold.get(h, f)
    return seed_fold, train_fold
