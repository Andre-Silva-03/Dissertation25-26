# Dynamic Product Graphs for Retail Demand Forecasting

> **MSc dissertation · Faculty of Engineering, University of Porto (FEUP) · LIACC**
> Can a forecaster for one product learn from the products that *currently behave like it*? This project builds a **new similarity graph of the catalogue every day**, encodes it with **Graph2Vec, GCN or GAT**, and fuses the result into **LSTM** and **time-distributed MLP** forecasters. Every claim is then tested with a **product-level, seed-aware statistical protocol**: Friedman/Nemenyi, Wilcoxon-Holm and a hierarchical bootstrap.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-deep%20learning-ee4c2c)
![PyG](https://img.shields.io/badge/PyTorch%20Geometric-GNNs-3c2179)
![NetworkX](https://img.shields.io/badge/NetworkX-graphs-2c7fb8)
![SciPy](https://img.shields.io/badge/SciPy%20%2B%20scikit--posthocs-statistics-8caae6)

📄 Manuscript: [*Dynamic Product Graphs for Retail Demand Forecasting: A Magnitude–Direction Trade-off Analysis of Graph2Vec, GCN, and GAT Encoders*](IEEE_Access___Paper_MSc_Andrý_Silva.pdf) (A. Silva, M. Santos, J. Borges, L. P. Reis)

---

## Table of Contents
1. [Motivation](#1-motivation)
2. [Data & Benchmark Construction](#2-data--benchmark-construction)
3. [Model Construction](#3-model-construction)
4. [Statistical Evaluation](#4-statistical-evaluation)
5. [Results](#5-results)
6. [Scalability](#6-scalability)
7. [Repository Structure](#7-repository-structure)
8. [How to Run](#8-how-to-run)

---

## 1. Motivation

Most retail forecasting systems treat each SKU as an **isolated time series**. They ignore substitution, complementarity and shared promotions, which link products together. Graph Neural Networks work well where a physical topology exists (roads, power grids), but **a retail catalogue has no natural graph**. Any relationships have to be *inferred from demand itself*, and they change over time.

This work asks:
- Can **dynamic, data-driven product graphs** improve local demand forecasts, without a predefined catalogue structure?
- Is it better to encode the graph **offline** (Graph2Vec, frozen) or **end-to-end** (GCN/GAT, trained jointly with the forecaster)?
- Do any observed gains **survive rigorous statistical testing** once you account for how the experiments were designed?

## 2. Data & Benchmark Construction

- **761 days** of daily item-store sales for **1,427 products** (Jan 2021 – Feb 2023), with product hierarchy and promotional flags.
- **Demand-pattern classification (ADI–CV², Syntetos et al.).** Each product is labelled *smooth*, *erratic*, *intermittent* or *lumpy* using the Average Demand Interval (cut-off 1.32) and the squared coefficient of variation of non-zero demand (cut-off 0.49).
- **Curated benchmark:** smooth and erratic products (972) → volume threshold of ≥ 12,500 units → **60 products** that are regular but volatile.
- **Chronological split:** 547 training days / 61 validation days / a **153-day unseen test horizon** covering the Q4 peak season (Thanksgiving, Black Friday, Christmas, New Year).
- **28 exogenous features:** calendar, holidays and holiday proximity.

## 3. Model Construction

```
 sales windows ──► similarity ego-graph (one per day) ──► graph encoder ──► z_t ─┐
                                                                                 ├─► [ y_t ‖ exog_t ‖ z_t ] ─► LSTM / TD-MLP ─► ŷ_{t+1}
 target series y_t + 28 exogenous features ──────────────────────────────────────┘
```

### 3.1 Dynamic graph construction
- For every product and every day, a **30-day sliding window** of sales is compared against every other product in the catalogue.
- Two similarity criteria: **Spearman rank correlation** and the **Complexity-Invariant Distance (CID)**. The code also supports DTW, SBD, MSM, EDR, LCSS and more.
- Products that pass an adaptive threshold become neighbours of the target, which gives an **ego-graph** of about 2–10 nodes. The similarity score becomes the **edge weight**, with distances mapped to `1/(1+d)` so that larger always means more similar.
- Neighbourhoods change very quickly. For one product there are about 12 neighbours per window but **571 distinct neighbours** over the training period, and the most persistent appears in only 19% of windows. This is why the graph is rebuilt every day rather than fixed.

### 3.2 Node features
Each node is a product, described by its sales window: scalar statistics (mean, std, min, max, slope, zero-fraction, …), the raw window, or **catch22/catch24** time-series shape features. A single resolver (`resolve_feature_names`) defines the features, so the dataset build, the inference-time patching and the ablations always agree.

### 3.3 Graph encoders
| Encoder | Paradigm | Architecture |
|---|---|---|
| **Graph2Vec** | Decoupled, offline | Weisfeiler-Lehman relabelling → Doc2Vec (PV-DBOW) graph embedding (frozen) → small trainable projection |
| **GCN** | End-to-end, inductive | `GCNConv → ReLU → Dropout → GCNConv → LayerNorm`, with similarity as the edge weight |
| **GAT** | End-to-end, inductive | Custom **`EdgeWeightedGATConv`** (4 heads → 1 head) |

**`EdgeWeightedGATConv`** is a custom layer. Standard GAT only uses edge attributes as an additive bias in the attention logits. Here, each softmax attention coefficient is **multiplied by the edge similarity and renormalised per node**. A low-similarity neighbour is therefore always down-weighted, while the attention itself stays learned.

### 3.4 Fusion with the temporal backbone
- One graph per lookback step: the embedding `z_t` is **concatenated with the target's own demand and exogenous features at every step** of a 30-step lookback.
- `B × L` small graphs are batched into a single PyG `Batch`, encoded in one pass and reshaped to `(B, L, d_g)`.
- **Heads:** an LSTM, or a time-distributed MLP (a shared MLP applied per step, pooling the last step with the window mean).
- **6 hybrid models** ({Graph2Vec, GCN, GAT} × {LSTM, MLP}) share one interface, dataset, training loop and inference code. Setting `ablate_z = True` zeroes the graph signal for **ablation studies**.

### 3.5 Leak-safe recursive forecasting
The 153-day horizon is forecast **autoregressively**. After each step, the prediction is appended to the target's history, its ego-graph is **rebuilt from data strictly before the forecast day**, the target node's features are patched, and lag and rolling features are recomputed. **The target's own future values never leak into its inputs.**

### 3.6 Baselines and reviewer controls
Graph-free **LSTM** and **MLP** (same features, same protocol), **Seasonal-Naive**, **PatchTST**, plus controls designed to isolate *where* any gain comes from:
- **Neighbour-channel models** (`nbr_lstm`, `nbr_mlp`) receive the top-k neighbours' demand as plain input channels. *Is it the graph topology, or just the extra data?*
- **Deployable variants** replace the neighbours' future demand with their own seasonal-naive forecast.
- **Static-graph variants** use one density-matched ego-graph of the most persistent neighbours. *Is rebuilding the graph every day actually necessary?*

## 4. Statistical Evaluation

Every model is trained on **60 products × 10 random seeds** (600 runs per model) and evaluated on **MAE** (magnitude) and **POCID** (prediction of change in direction). Comparisons are made **within a fixed backbone** (an LSTM pool and an MLP pool), so that any difference comes from the graph signal alone. The framework follows Demšar (2006) and is implemented in [`Statistical Analysis/statistical_analysis.py`](Statistical%20Analysis/statistical_analysis.py).

### 4.1 The independence problem
The 10 seeds of a product are retrainings on the **same series and the same test window**, so they are **not independent**. Treating 600 runs as 600 Friedman blocks shrinks the Nemenyi critical difference by about √10 and **overstates significance**. The pipeline therefore measures the dependence first:

| Metric / pool | Rank ICC between seeds | Design effect | Effective N (of 600) |
|---|:---:|:---:|:---:|
| MAE · LSTM | 0.43 | 4.9 | 122 |
| MAE · MLP | 0.48 | 5.3 | 113 |
| POCID · LSTM | 0.36 | 4.3 | 141 |
| POCID · MLP | 0.42 | 4.8 | 124 |

The 600 runs carry roughly the information of **only 113–141 independent observations**.

### 4.2 Testing layers
| Layer | What it does | Role |
|---|---|---|
| **1. Seed dependence** | Intra-product rank ICC, design effect, effective N | Quantifies how much the naive analysis overstates the evidence |
| **2. Product level** | Seeds averaged per product (N = 60): **Friedman**, **Iman-Davenport**, **Kendall's W**, **Nemenyi + CD diagrams**; pairwise **Wilcoxon signed-rank with Holm** correction, **rank-biserial effect sizes**, **BCa bootstrap CIs** | **Primary analysis** |
| **3. Hierarchical bootstrap** | 10,000 paired resamples of *products*, with seeds kept nested: CIs for mean differences and average ranks, **P(best)** per model | Uncertainty that respects the design |
| **4. 600 blocks** | The naive (product × seed) Friedman/Nemenyi | Kept only to *show* how much it overstates |
| **5. Per seed** | Friedman on each seed's 60 products + rank stability | Checks robustness to initialisation |
| **6. Agreement table** | Does each pairwise conclusion survive all of the above? | Final, conservative verdict |

### 4.3 Why it matters
<p align="center">
  <img src="docs/figures/cd_mae_lstm_600blocks.png" width="49%" alt="CD diagram, 600 seed-level blocks"/>
  <img src="docs/figures/cd_mae_lstm_products.png" width="49%" alt="CD diagram, 60 product-level blocks"/>
</p>

*Left: the naive 600-block analysis (Nemenyi CD = 0.37). Right: the product-level analysis (N = 60, CD = 1.16).* Several conclusions that look significant with 600 blocks, such as **GCN vs. Graph2Vec**, **disappear** once products are treated as the independent unit. The agreement table records, pair by pair, which conclusions are robust and which come only from pseudo-replication.

## 5. Results

Product-level average ranks on **MAE** (1 = best; Spearman graph):

| Pool | Graph-free baseline | Graph2Vec | GCN | GAT |
|---|:---:|:---:|:---:|:---:|
| LSTM | **1.98** | 2.12 *(tied)* | 2.72 | 3.18 |
| MLP | **2.05** | 2.18 *(tied)* | 2.78 | 2.98 |

- **The Friedman test rejects equal performance** in every metric × backbone configuration.
- **Graph2Vec matches the graph-free baselines on magnitude.** The difference is not significant under any test.
- **The end-to-end GCN/GAT hybrids are significantly worse on MAE.** Under an MSE training objective, node-level neighbourhood aggregation behaves like noise for magnitude.
- **All learned models clearly beat Seasonal-Naive** (≈ 13% lower MAE for the LSTM, rank-biserial r ≈ 0.81).
- **Gains and losses depend on the product, not the architecture.** A product that benefits (or suffers) tends to do so across Graph2Vec, GCN and GAT alike, so the product's neighbourhood, not the encoder, decides whether relational information helps.
- The manuscript analyses the **direction of demand change (POCID)** and the resulting magnitude–direction trade-off in detail.

## 6. Scalability

Benchmarked over **500 products** on CPU. Ego-graphs are small and the networks are lightweight, so CPU execution is competitive once GPU transfer overhead is counted.

| Model | Graph build (s) | Train (s/product) | Inference (s/product) |
|---|:---:|:---:|:---:|
| LSTM baseline | — | 8.2 | 0.17 |
| Graph2Vec–LSTM | 3.0 | 45.2 | **1.27** |
| GCN–LSTM | 3.0 | 59.9 | 0.49 |
| GAT–LSTM | 3.2 | **101.8** | 0.67 |

**Training and serving costs invert.** GAT is the most expensive to *train*, because of multi-head attention. Graph2Vec is the most expensive to *serve*, because it must re-run Weisfeiler-Lehman relabelling and Doc2Vec inference at every recursive step. This difference matters directly for deployment decisions.

## 7. Repository Structure

```
├── EDA/                         # Exploratory analysis, ADI–CV² classification, dataset building
├── dataset/                     # Feather datasets (raw, classified, benchmark subset)
├── model_utils/                 # Graph, node-feature, calendar and plotting utilities
├── Baselines/                   # LSTM, MLP, Seasonal-Naive, PatchTST, DLinear (+ shared window forecasting)
├── Graph2vec/                   # Graph2Vec experiments
├── GNN/
│   ├── GCN_GAT_Graph2Vec_Assemble_InferenceFix/   # Main hybrid models + experiment runners
│   │   └── README.md            # ⚙️ Detailed technical documentation of every module
│   └── GCN_GAT_Graph2Vec_Fully_Deployable_Rollout/ # Fully deployable rollout variant
├── Statistical Analysis/        # Statistical evaluation pipeline, CD diagrams, tables (LaTeX + CSV)
├── Scalability Analysis/        # Timing benchmark (500 products) + plots
├── docs/figures/                # Figures used in this README
└── IEEE_Access___Paper_MSc_Andrý_Silva.pdf   # Manuscript
```

For module-level details (graph builders, node-feature presets, `EdgeWeightedGATConv`, batching, recursive inference, runners), see the **[technical README](GNN/GCN_GAT_Graph2Vec_Assemble_InferenceFix/README.md)**.

## 8. How to Run

```bash
# Core dependencies
pip install torch torch-geometric networkx gensim pycatch22 pandas numpy scipy scikit-posthocs matplotlib

# 1. Build the datasets (classification + benchmark subset)
python EDA/build_datasets.py

# 2. Train and evaluate all hybrids and baselines (parallel over seeds/products, resumable)
python GNN/GCN_GAT_Graph2Vec_Assemble_InferenceFix/graph2vec_gcn_gat_assmble_parallelized_workers.py

# 3. Run the full statistical evaluation → Statistical Analysis/Results/<csv>/
python "Statistical Analysis/statistical_analysis.py"
```

Interrupted runs **resume automatically**: rows already present in the results CSV are skipped.

## Tech Stack

Python · PyTorch · PyTorch Geometric · NetworkX · gensim (Doc2Vec) · pycatch22 · pandas · NumPy · SciPy · scikit-posthocs · Matplotlib

---

*Co-authors: Moisés Santos, José Borges and Luís Paulo Reis, Department of Informatics Engineering, FEUP, and LIACC.*
