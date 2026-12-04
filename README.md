# GNN vs. PageRank-Style Methods for Scalable Web-Spam Detection

**Course:** CS-895 Big Data Analytics, Fall 2026  
**Institution:** National University of Sciences and Technology (NUST), Islamabad  
**Authors:** Asma Bibi (536901), Nimra Hashmi (539346)

## Project Overview

This project investigates scalable web-spam detection using graph processing, machine learning, and Graph Neural Networks. It compares PageRank, TrustRank, Random Forest, and GraphSAGE approaches using the WEBSPAM-UK2007 dataset.

Apache Spark is used for graph processing, feature engineering, synthetic attack generation, and scalability experiments.

## Dataset

The experiments use WEBSPAM-UK2007:

- 111,305 hosts with link information
- 1,836,441 directed links
- 6,053 hosts with decided labels
- 344 spam hosts
- 5,709 non-spam hosts
- 426 undecided hosts

Raw dataset files are not included in this repository. They must be obtained separately and placed in `data/raw/`.

Dataset: https://chato.cl/webspam/datasets/uk2007

## Methods

The evaluated approaches include:

1. PageRank
2. TrustRank
3. PageRank/TrustRank ratio
4. Random Forest using host features
5. Random Forest with ranking features
6. Random Forest with ranking and MinHash/LSH features
7. Attack-augmented Random Forest
8. GraphSAGE
9. GraphSAGE with ranking features

The augmented Random Forest uses star and clique attack-generated training examples.

## Synthetic Link-Farm Attacks

Five synthetic attack structures are evaluated:

- **Star:** Links organized around a central hub.
- **Clique:** Dense mutual connections among websites.
- **Bipartite:** Connections between two groups.
- **Mixed:** A combination of linking structures.
- **Camouflage:** Less obvious linking patterns.

Attack-size settings are 1%, 3%, and 5%. GraphSAGE attack evaluations are available for the 5% setting.

## Experimental Protocol

The supervised evaluation uses a 60% training, 20% validation, and 20% test split, grouped by third-level domain. Undecided hosts are excluded from supervised evaluation.

Seed counts vary by experiment:

| Experiment | Seeds |
|---|---:|
| Ranking baselines, standard RF clean evaluation | 5 |
| Augmented RF clean evaluation | 3 |
| GraphSAGE clean evaluation | 3 |
| Attack evaluations | 3 |

AUC-PR is the primary clean-data metric. Recall at fixed 1% and 5% false-positive-rate operating points is also evaluated.

Attack thresholds are selected using clean validation non-spam hosts and held fixed during attack evaluation.

Attack size and false-positive rate are different quantities. For example, a 5% attack-size experiment does not imply a 5% false-positive rate.

## Clean Evaluation Results

The following results are taken from `results/summary.csv`.

| Model | AUC-PR (mean ± SD) | Seeds |
|---|---:|---:|
| PageRank | 0.080 ± 0.013 | 5 |
| TrustRank | 0.079 ± 0.011 | 5 |
| PageRank/TrustRank ratio | 0.079 ± 0.011 | 5 |
| Random Forest (features) | 0.374 ± 0.050 | 5 |
| Random Forest + rank | 0.366 ± 0.051 | 5 |
| Random Forest + rank + LSH | 0.377 ± 0.050 | 5 |
| Random Forest + rank + LSH + augmentation | **0.415 ± 0.042** | 3 |
| GraphSAGE | 0.343 ± 0.036 | 3 |
| GraphSAGE + rank | 0.290 ± 0.019 | 3 |

The augmented Random Forest achieved the highest recorded clean AUC-PR. Attack evaluation considers both recall on attacked spam hosts and false-positive rates on attacked benign controls. Improved attack recall can come with an increase in benign false positives.

## Big-Data Processing and Scalability

Spark is used for:

- Graph ETL and Parquet processing
- PageRank and TrustRank computation
- Attack-related graph feature generation
- MinHash/LSH feature processing
- Synthetic graph scalability experiments

The largest recorded synthetic scaling experiment processed:

- 2,000,000 nodes
- 20,752,653 edges
- 10 PageRank iterations
- 178.39 seconds recorded runtime
- Approximately 2,854.94 MB recorded shuffle volume

These are observed measurements from the experimental environment, not a guarantee of linear scalability.

Detailed measurements are available in `results/cost.csv`.

## Leakage Evaluation

The project compares random splitting with domain-grouped splitting to investigate the effect of related hosts appearing across training and testing partitions.

Results are available in `results/leakage.csv`.

## Repository Structure

- `src/` — ETL, graph processing, features, attacks, models, evaluation, and scaling scripts
- `tests/` — project tests
- `results/summary.csv` — aggregated evaluation results
- `results/metrics_all.csv` — per-seed evaluation metrics
- `results/cost.csv` — runtime and shuffle measurements
- `results/leakage.csv` — split leakage comparison
- `requirements.txt` — Python dependencies

Raw datasets, virtual environments, temporary Spark files, intermediate data, and model checkpoints are excluded from version control.

## Software and Hardware Environment

**Hardware**
- 12th Gen Intel Core i5-1245U
- 10 CPU cores / 12 logical processors
- 15.64 GB RAM

**Software**
- Windows
- Python 3.11.9
- Eclipse Temurin Java 17.0.18
- PySpark 4.3.0
- Pandas 2.3.3
- NumPy 2.4.6
- scikit-learn 1.9.1
- PyTorch 2.15.0+cpu
- PyTorch Geometric 2.8.1

Experiments were executed in a local CPU environment. GPU acceleration is not claimed.

## Reproducibility

To reproduce the experiments:

1. Install Python and Java.
2. Create and activate a virtual environment.
3. Install dependencies from `requirements.txt`.
4. Obtain WEBSPAM-UK2007 separately.
5. Place the required raw files in `data/raw/`.
6. Check dataset paths and experiment settings in `src/config.py`.
7. Execute the required pipeline scripts in the appropriate order.

The published result tables represent recorded experimental runs. Reproduction requires the dataset, compatible dependencies, configuration, and pipeline execution.

## Limitations

- The experiments use host-level features rather than raw page content.
- Synthetic attacks represent selected link-farm structures, not every real-world spam strategy.
- Dataset-provided features are not recomputed on attacked graphs.
- GraphSAGE results represent the implemented configuration, not every possible GNN architecture.
- Experiments use three or five seeds depending on the model and condition.
- Scalability measurements come from local hardware, not a distributed cluster benchmark.

## Technologies

Python, Apache Spark, PySpark, Parquet, scikit-learn, PyTorch, PyTorch Geometric, GraphSAGE, and MinHash/LSH.
