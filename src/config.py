"""Central configuration. Change values here, nowhere else."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
ATTACK_DIR = PROC / "attacks"          # attacks on TEST spam hosts (evaluation)
AUG_DIR = PROC / "aug"                  # attacks on TRAIN spam hosts (training-time augmentation)
RES = ROOT / "results"
SCORES = RES / "scores"
MODELS = RES / "models"

# Raw file names (WEBSPAM-UK2007). Adjust if your downloaded names differ.
_GRAPH_CANDIDATES = [RAW / "uk-2007-05.hostgraph_weighted.graph-txt.gz",   # LAW adjacency format
                     RAW / "uk-2007-05.hostgraph_weights.txt.gz",           # edge-list format
                     RAW / "uk-2007-05.hostgraph.txt.gz"]
HOSTGRAPH_FILE = next((p for p in _GRAPH_CANDIDATES if p.exists()), _GRAPH_CANDIDATES[0])
HOSTGRAPH_FORMAT = "auto"          # "auto" | "adjacency" | "edgelist"
LABEL_FILES = [("set1", RAW / "WEBSPAM-UK2007-SET1-labels.txt"),    # official training labels (from the label archives)
               ("set2", RAW / "WEBSPAM-UK2007-SET2-labels.txt")]    # official test labels
HOSTNAMES_FILE = RAW / "WEBSPAM-UK2007-hostnames.txt"               # "hostid hostname", used for domain-grouped splits
_FEATURE_CANDIDATES = [                                     # any that exist are used (first column = hostid)
    "uk-2007-05.obvious_features.csv.gz",                   # set 1: pages in host, host-name length
    "uk-2007-05.link_based_features.csv.gz",                # set 2a: in/out-degree, PageRank, TrustRank, ...
    "uk-2007-05.content_based_features.csv.gz",             # set 3a: content statistics
    # "uk-2007-05.link_based_features_transformed.csv.gz",  # set 2b (68 MB): optional, ratios/logs of 2a
    "uk-2007-05.obvious_features.csv", "uk-2007-05.link_based_features.csv", "uk-2007-05.content_based_features.csv",
]
FEATURE_FILES = [RAW / n for n in _FEATURE_CANDIDATES]

SEEDS = [0, 1, 2, 3, 4]            # repeated stratified splits
N_FOLDS = 5                        # grouped 5-fold: 1 fold test, 1 fold val, 3 folds train (60/20/20), grouped by domain

# PageRank / TrustRank
DAMPING = 0.85
PR_ITERS = 20
TRUST_FOLDS = 2                    # held-out-seed folds for training hosts

# Attacks
ATTACK_TYPES = ["star", "clique", "bipartite", "mixed", "camouflage"]
ATTACK_SEEDS = [0, 1, 2]           # fewer seeds than clean runs: each attacked graph needs a PageRank + TrustRank run
ATTACK_PCTS = [1, 3, 5]            # injected hosts as % of all nodes
BENIGN_RATIO = 1.0                 # attacked NONSPAM hosts per attacked spam host (matched control: being attacked must not reveal the label)
TARGET_FRAC = 0.5                  # fraction of TEST spam hosts attacked; the rest are an untouched control
CLIQUE_GROUP = 30                  # max clique / bipartite group size

AUG_TRAIN_TYPES = ["star", "clique"]   # farm types used for augmentation; the others are UNSEEN at test time

# Evaluation
FPR_TARGETS = [0.01, 0.05]

# GNN
GNN_HIDDEN = 64
GNN_EPOCHS = 200
GNN_PATIENCE = 30
GNN_LR = 0.01
