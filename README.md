# GNN vs PageRank-style methods for scalable web-spam detection (CS-895 BDA project)

Compares PageRank/TrustRank ranking, a feature-based classifier, a GNN, and a rank-augmented GNN on
WEBSPAM-UK2007, under injected link-farm attacks, with runtime/shuffle cost measured.
Group: Asma Bibi (536901), Nimra Hashmi (539346).

## Pipeline
| Step | Script | Tech | Output |
|---|---|---|---|
| 1 | `src/etl.py` | **PySpark** / Parquet | `data/processed/{edges,nodes,features}.parquet`, 5 stratified splits |
| 2 | `src/rank_features.py` | **PySpark** graph processing (PageRank, TrustRank with held-out seeds, degrees) | `data/processed/rank/` |
| 3 | `src/attacks.py` | star / clique / bipartite / mixed / camouflage farms; ranks recomputed in Spark | `data/processed/attacks/` |
| 4 | `src/baselines.py` | ranking-only scores, random forest (with/without rank features) | `results/scores/` |
| 5 | `src/train_gnn.py` | PyTorch Geometric GraphSAGE/GAT (with/without rank features) | `results/scores/` |
| 6 | `src/minhash_lsh.py` | **Spark MLlib** MinHash/LSH (+ optional FP-growth) | `results/minhash_summary.json` |
| 7 | `src/evaluate.py` | one shared evaluation for every model | `results/summary.csv`, `metrics_all.csv` |
| 4b | `src/lsh_features.py` | **Spark** MinHash/LSH + SQL window features (no labels) | `data/processed/lsh.parquet` |
| 8 | `src/leakage.py` | random vs domain-grouped split | `results/leakage.csv` |
| 9 | `src/scaling.py` | **PySpark** scaling of PageRank on large synthetic web graphs | `results/cost.csv` |
| 10 | `src/make_plots.py` | figures | `results/figures/` |

BDA techniques implemented: (1) distributed graph processing (PageRank/TrustRank), (2) MinHash/LSH, (3) optional FP-growth.
Cost table: `results/cost.csv` (seconds and Spark shuffle-write bytes per stage).

## Proposed architecture: attack-aware Spark detection pipeline
```
raw graph + labels --Spark ETL--> Parquet --+--> Spark PageRank / TrustRank (held-out seeds)  --+
                                           +--> Spark MinHash/LSH near-duplicate features    --+--> detectors
Spark attack generator --(a) attacked TEST spam: evaluation, frozen models                         (RF / GNN)
                       --(b) attacked TRAIN spam: attack-augmented training (seen: star, clique)
                                  evaluation on UNSEEN farm types: bipartite, mixed, camouflage
```
Claim to test (report whichever way it comes out): do (1) LSH near-duplicate features and (2) attack-augmented training
improve detection of attacked spam, including farm types never seen in training? Models: `clf_feat` < `clf_rank` < `clf_full`
(+LSH) < `clf_full_aug` (+augmentation). Seen/unseen farm types are flagged in `metrics_all.csv` (`farm_seen_in_aug`).

## What is new / impactful here
1. **Same-data comparison** of ranking, classifier, GNN and rank-augmented GNN, with domain-grouped splits.
2. **Leakage experiment** (`src/leakage.py`): quantifies how much a naive random split inflates scores.
3. **Attack robustness**: frozen models, recomputed graph features, 5 farm/camouflage designs.
4. **Big-data scaling** (`src/scaling.py`): same Spark PageRank on graphs up to tens of millions of edges; time and shuffle volume.
5. **Figures** for the report: `python -m src.make_plots`.

## Setup
Python 3.9-3.11, Java 11/17 (`java -version`). On Windows use WSL2.
```
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt        # install torch first if torch_geometric fails
```
Put the WEBSPAM-UK2007 files in `data/raw/` (from https://chato.cl/webspam/datasets/uk2007 ; do not commit raw data):
* labels SET1 + SET2 and hostnames (already included in this repo's `data/raw/`, extracted from the label archives)
* **host graph** `uk-2007-05.hostgraph_weights.txt.gz` (lines `src dst weight`) - REQUIRED
* host feature CSVs (link-based / content-based) - optional but recommended
Set the exact file names in `src/config.py`.

## Smoke test first (2 minutes)
```
python -m src.make_synthetic --hosts 3000      # fake data in the real file format
./run_all.sh
```
Then delete `data/` and `results/`, put the real files in `data/raw/`, and rerun.

## Experimental protocol (what makes the comparison fair)
* Same test hosts and same 5 split seeds for every model; "undecided" hosts excluded.
* Splits are **grouped by third-level domain** (as the dataset authors did for SET1/SET2) so hosts of one domain never
  sit in both train and test. Real counts: 6,053 decided hosts, 344 spam; each test split has about 1,212 hosts / 69 spam.
  The official SET1/SET2 assignment is kept in the `official_set` column of `nodes.parquet` (usable as an extra check).
* AUC-PR (spam = positive) is the main metric, plus recall at 1% and 5% FPR, F1; mean and std over seeds.
* Thresholds chosen on clean validation hosts only, then frozen for attacked graphs.
* TrustRank seeds = train nonspam hosts only; train hosts scored with held-out seed folds (no label leakage).
* Attacks target a random 50% of the test-split spam hosts (`TARGET_FRAC`); the other half is an untouched control.
  The key attack metric is `tgt_recall@fpr*` (recall on attacked hosts, threshold from clean validation) vs `tgt_recall_clean@fpr*`
  (same hosts before the attack). Overall AUC-PR under attack is NOT a fair attack metric, because injected links alone can mark the targets; models are frozen, graph features (PageRank, TrustRank, degrees) recomputed.
  Dataset-provided features are not recomputed on attacked graphs (limitation, stated in the report).

## Known deviations from the papers (keep this list in the report)
* [6]: no raw page content, so only the documented host features; full-batch GNN, not the inductive sampled-subgraph setup.
* [3]: attacks injected into WEBSPAM-UK2007, not Common Crawl graphs.
* [4]: used as the idea behind rank-augmented features; not reproduced on AMLSim in this version.
