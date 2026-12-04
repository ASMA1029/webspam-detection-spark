"""Pure-python checks (no Spark needed): attack generator, metrics, thresholds."""
import numpy as np
import pandas as pd

from src import config as C
from src.attacks import make_attack
from src.evaluate import recall_at_fpr


def toy(n=2000, seed=0):
    rng = np.random.RandomState(seed)
    label = np.where(rng.rand(n) < 0.7, np.where(rng.rand(n) < 0.1, 1.0, 0.0), np.nan)
    nodes = pd.DataFrame({"id": np.arange(n), "label": label})
    for s in range(3):
        sp = np.full(n, None, dtype=object)
        lab = np.where(~np.isnan(label))[0]
        rng.shuffle(lab)
        a, b = int(.6 * len(lab)), int(.8 * len(lab))
        sp[lab[:a]], sp[lab[a:b]], sp[lab[b:]] = "train", "val", "test"
        nodes[f"split_{s}"] = sp
    edges = pd.DataFrame({"src": rng.randint(0, n, 8000), "dst": rng.randint(0, n, 8000)})
    return edges[edges.src != edges.dst].drop_duplicates(), nodes


def test_attacks():
    edges, nodes = toy()
    for kind in C.ATTACK_TYPES:
        out, meta = make_attack(edges, nodes, kind, 5, 0)
        assert (out.src != out.dst).all(), kind                      # no self loops
        assert len(out) > len(edges), kind
        if kind != "camouflage":
            assert abs(meta["injected_hosts"] - round(2000 * 0.05)) <= len(meta["targets"]) + len(meta["benign_targets"]), kind
            n_test_spam = int(((nodes["split_0"] == "test") & (nodes.label == 1)).sum())
            assert len(meta["targets"]) < n_test_spam, "some test spam must stay untouched as control"
            assert out.dst.max() < len(nodes) + meta["injected_hosts"]
        sp = nodes["split_0"].values
        tg = nodes.set_index("id").loc[meta["targets"]]
        assert (tg.label == 1).all() and (tg["split_0"] == "test").all()   # targets are test-split spam only
        bn = nodes.set_index("id").loc[meta["benign_targets"]]
        assert len(bn) > 0 and (bn.label == 0).all() and (bn["split_0"] == "test").all()   # matched nonspam controls
        assert not set(meta["targets"]) & set(meta["benign_targets"])
        print(kind, meta["injected_hosts"], "hosts", meta["injected_edges"], "edges")


def test_recall_at_fpr_uses_val_threshold():
    rng = np.random.RandomState(1)
    vy = np.r_[np.zeros(1000), np.ones(100)]
    vs = np.r_[rng.randn(1000), rng.randn(100) + 3]
    ty, ts = vy.copy(), np.r_[rng.randn(1000), rng.randn(100) + 3]
    r = recall_at_fpr(vy, vs, ty, ts, 0.05)
    assert 0.7 < r <= 1.0
    thr = np.quantile(vs[vy == 0], 0.95)
    assert abs((vs[vy == 0] > thr).mean() - 0.05) < 0.01


def test_leakage_detects_duplicate_groups():
    from src.leakage import compare_splits
    rng = np.random.RandomState(0)
    n_groups, per = 400, 4
    gy = (rng.rand(n_groups) < 0.15).astype(int)
    centers = rng.randn(n_groups, 6)                    # features identify the DOMAIN, not the label
    groups = np.repeat(np.arange(n_groups), per)
    X = centers[groups] + 0.01 * rng.randn(len(groups), 6)
    y = gy[groups]
    df = compare_splits(X, y, groups, [0, 1])
    m = df.groupby("split").auc_pr.mean()
    print(m.round(3).to_dict())
    assert m["random_split"] > m["domain_grouped_split"] + 0.2    # random split is clearly inflated


def test_hostgraph_both_formats():
    import gzip, tempfile, pathlib
    from src.hostgraph import read_edges_pandas
    d = pathlib.Path(tempfile.mkdtemp())
    with gzip.open(d / "adj.gz", "wt") as f:          # LAW-style: header N, line i = successors of node i
        f.write("4\n1:3 2:1\n2\n\n0:5\n")
    a = read_edges_pandas(d / "adj.gz")
    assert sorted(map(tuple, a.values.tolist())) == [(0, 1), (0, 2), (1, 2), (3, 0)], a
    with gzip.open(d / "el.gz", "wt") as f:           # edge list with header
        f.write("3\n3 9 1\n6 3 1\n")
    b = read_edges_pandas(d / "el.gz")
    assert sorted(map(tuple, b.values.tolist())) == [(3, 9), (6, 3)], b


def test_train_split_attacks_and_augmentation_rows():
    from src.baselines import make_training_set
    edges, nodes = toy()
    out, meta = make_attack(edges, nodes, "clique", 5, 1, target_split="train")
    tg = nodes.set_index("id").loc[meta["targets"]]
    assert (tg.label == 1).all() and (tg["split_1"] == "train").all() and meta["target_split"] == "train"
    Xt = pd.DataFrame(np.random.RandomState(0).randn(50, 3), columns=list("abc"), index=np.arange(50))
    Xa = pd.DataFrame(np.random.RandomState(1).randn(7, 3), columns=list("abc"), index=np.arange(7))
    X2, y2 = make_training_set(Xt, np.zeros(50, dtype=int), [Xa])
    assert len(X2) == 57 and len(y2) == 57 and y2[-7:].sum() == 7 and y2[:50].sum() == 0
    X3, y3 = make_training_set(Xt, np.zeros(50, dtype=int), [])
    assert len(X3) == 50
    Xb = pd.DataFrame(np.random.RandomState(2).randn(5, 3), columns=list("abc"), index=np.arange(5))
    X4, y4 = make_training_set(Xt, np.zeros(50, dtype=int), [Xa], [Xb])
    assert len(X4) == 62 and y4[50:57].sum() == 7 and y4[57:].sum() == 0     # attacked spam -> 1, attacked nonspam -> 0


def test_trustrank_folds_never_use_own_seed():
    from src.splits import assign_folds
    rng = np.random.RandomState(0)
    train_ids = np.arange(1000)
    good = train_ids[rng.rand(1000) < 0.6]
    for k in (2, 3):
        seed_fold, train_fold = assign_folds(good, train_ids, k, 5)
        assert set(train_fold) == set(train_ids)
        for h in good:                                   # scoring fold == seed fold => own seed excluded when scoring
            assert train_fold[h] == seed_fold[h]
        for f in range(k):                               # seeds used for fold f exclude every seed of fold f
            used = [h for h in good if seed_fold[h] != f]
            assert not any(train_fold[h] == f for h in used)


if __name__ == "__main__":
    test_attacks(); test_recall_at_fpr_uses_val_threshold(); test_leakage_detects_duplicate_groups(); test_hostgraph_both_formats(); test_train_split_attacks_and_augmentation_rows(); test_trustrank_folds_never_use_own_seed(); print("all tests passed")
