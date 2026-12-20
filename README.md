# Leakage-Free Multiclass IoT/IIoT Network Intrusion Detection (`TON_IoT`)

![Python](https://img.shields.io/badge/Python-3.10.21-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.7.2-F7931E?logo=scikitlearn&logoColor=white)
![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-0.14.2-2B5C8F)
![SHAP](https://img.shields.io/badge/SHAP-0.49.1-FF0051)
![LIME](https://img.shields.io/badge/LIME-0.2.0.1-4A7C59)
![License](https://img.shields.io/badge/License-MIT-green.svg)

> **End-to-End Machine Learning & Explainable AI NIDS Pipeline** — Developed within the **MSc in Cybersecurity `[LM-66]`**, *Artificial Intelligence for Cybersecurity `[931II]`* course (AY 2026–2027) at the **University of Pisa** (Instructors: Prof. Francesco Marcelloni, Dr. Fabrizio Ruffini).  
> This repository delivers a **strictly leakage-free, statistically validated multiclass Network Intrusion Detection System (NIDS)** trained on **190,474 deduplicated Zeek flows** across **10 classes** (`normal` + 9 cyber-attack categories) from the **UNSW Canberra `TON_IoT Network Dataset`**. By eliminating exact duplicates (`20,569` rows) and static testbed endpoint identifiers (`src_ip`, `dst_ip`, `src_port` — which exhibited `96.3%–97.6%` single-class purity), our champion **`RandomForest Balanced (Tuned)`** pipeline achieves **`0.9637 ± 0.0037` Macro-F1**, **`0.9866 ± 0.0009` Weighted-F1**, **`99.94%` SOC binary detection rate (`0.35%` FPR)**, and **`58,545 flows/s`** CPU batch throughput — validated via **10 × 3 Nested Stratified Cross-Validation**, **Friedman & Holm–Bonferroni Wilcoxon tests**, **`TreeSHAP`/`LIME` explainability**, and a **real-time triage prototype (`48–67 ms/flow`)**.

| Info | Details |
| :--- | :--- |
| **Authors** | **Giovanni Del Bianco** & **Federico Pucci** |
| **Academic Context** | MSc in Cybersecurity (`LM-66`), *AI for Cybersecurity `[931II]`* — University of Pisa (AY 2026–2027) |
| **Dataset** | UNSW Canberra `TON_IoT Network Dataset` (`train_test_network.csv`: 211,043 raw / 190,474 deduplicated flows, 44 columns, 10 classes) |
| **Language** | Python `3.10.21` (CPU multi-core execution, `N_JOBS = 6`, `float32` compact tensors, `SEED = 42`) |
| **Core Stack** | `scikit-learn 1.7.2`, `imbalanced-learn 0.14.2`, `shap 0.49.1`, `lime 0.2.0.1`, `scipy`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `joblib` |
| **Key Concepts** | Anti-Leakage Pipelines, Topological Shortcut Auditing, Zeek Feature Engineering, Cost-Sensitive Learning vs. `SMOTE`, Nested Stratified CV (`10×3`), Non-Parametric Statistical Testing (Friedman + Wilcoxon–Holm + Bootstrap CI), Post-Hoc Threshold-Moving, `TreeSHAP` / `LIME` XAI |
| **Champion Result** | `RandomForest Balanced (Tuned)` — **Macro-F1: `0.9637 ± 0.0037`** · **Weighted-F1: `0.9866 ± 0.0009`** · **OvR ROC-AUC: `0.9984`** · **SOC Binary F1: `0.9992`** |
| **Objective** | Build a generalizable, interpretable, real-time NIDS capable of classifying IoT/IIoT intrusions without memorizing laboratory IP topology or leaking validation data. |

---

## Table of Contents

1. [Executive Summary & Engineering Highlights](#1-executive-summary--engineering-highlights)
2. [System Architecture & Pipeline Workflow](#2-system-architecture--pipeline-workflow)
3. [Problem Formulation & Evaluation Metrics](#3-problem-formulation--evaluation-metrics)
4. [Dataset Profile, EDA & Leakage Audits](#4-dataset-profile-eda--leakage-audits)
5. [Two-Layer Anti-Leakage Preprocessing Architecture](#5-two-layer-anti-leakage-preprocessing-architecture)
6. [Experimental Protocol & Exploratory 5-Fold Benchmark](#6-experimental-protocol--exploratory-5-fold-benchmark)
7. [Hyperparameter Optimization (`10×3` Nested Stratified CV)](#7-hyperparameter-optimization-103-nested-stratified-cv)
8. [Statistical Evaluation & Model Selection](#8-statistical-evaluation--model-selection)
9. [Per-Class Results, SOC Binary View & Error Analysis](#9-per-class-results-soc-binary-view--error-analysis)
10. [Comparison with the Scientific Literature](#10-comparison-with-the-scientific-literature)
11. [Explainability (XAI): `TreeSHAP`, `LIME` & White-Box Rules](#11-explainability-xai-treeshap-lime--white-box-rules)
12. [Real-Time SOC Triage Prototype](#12-real-time-soc-triage-prototype)
13. [Limitations & Future Work](#13-limitations--future-work)
14. [Reproducibility & Quick Start](#14-reproducibility--quick-start)
15. [Repository Architecture](#15-repository-architecture)
16. [References, Contributors & License](#16-references-contributors--license)

---

## 1. Executive Summary & Engineering Highlights

Published IoT intrusion detection benchmarks frequently report near-perfect accuracy (>98–99%) without addressing two pervasive sources of optimistic bias: **duplicate records leaking across train/validation splits** and **static testbed IP addresses acting as deterministic class proxies**. In a real-world Security Operations Center (SOC), models trained on laboratory topology fail as soon as host addresses change.

This project designs and rigorously evaluates a **production-oriented, leakage-free multiclass NIDS** across every stage of the data science lifecycle:

* **Data Hygiene & Leakage Auditing:** Removed **`20,569` exact duplicate flows (`9.75%`)** *prior* to cross-validation (preserving natural attack repetition frequencies) and audited endpoint purity, discovering that `src_ip` (`96.3%` mean purity) and `dst_ip` (`97.6%` mean purity) leak attack classes. Dropped `label`, `src_ip`, `dst_ip`, and ephemeral `src_port` a priori.
* **Domain-Specific Zeek Engineering:** Distinguished protocol-inactivity sentinels (`'-'`) from random missingness and engineered **12 generalizable network features** (protocol-activation flags, structural text lengths, Laplace-smoothed flow ratios, and IANA port categories).
* **Model-Appropriate Two-Layer Preprocessing:** Enforced strict fold isolation — **no numeric scaling** for invariant tree-based models (`DecisionTree`, `RandomForest`), and **`log1p` compression + z-score `StandardScaler`** strictly fitted inside training folds for gradient/distance-sensitive models (`LogisticRegression`, `MLPClassifier`).
* **Imbalance & Feature Selection Ablations:** Benchmarked natural baselines, cost-sensitive weighting (`class_weight='balanced'`), targeted `SMOTE + RandomUnderSampler`, and fold-internal Mutual Information selection (`SelectKBest(k=60)`), empirically diagnosing *why* linear Euclidean `SMOTE` interpolation degrades Precision on sparse one-hot protocol features.
* **Statistically Rigorous Selection:** Ran **`10 × 3` Nested Stratified Cross-Validation** (`1,030` total pipeline fits/refits across four model families) followed by omnibus **Friedman tests** and pairwise **Wilcoxon signed-rank tests** with **10,000-resample bootstrap 95% CIs** and **Holm–Bonferroni FWER adjustment** (`p_holm = 0.0117 < 0.05` across all 6 `Macro-F1` pairs).
* **Actionable XAI & Operational Prototype:** Validated engineered features using exact **`TreeSHAP`**, compared local attributions against **`LIME`** on unseen rare `mitm` traffic, extracted readable white-box `DecisionTree` rules, and built `classify_network_flow()` — an end-to-end real-time inference & triage engine incorporating confidence-based **DPI escalation (`τ_conf = 0.80`)**.

---

## 2. System Architecture & Pipeline Workflow

```mermaid
flowchart TD
    A["Raw Zeek Telemetry CSV<br/>(211,043 flows × 44 cols)"] --> B["Step 1–2: Schema, Sentinel '-' &<br/>Duplicate Audit (0 NaN, 22 sparse cols)"]
    B --> C["Exact Deduplication<br/>(-20,569 rows → 190,474 unique flows)"]
    C --> D["Layer 1 — Stateless Domain FE<br/>(ZeekDomainFeatureEngineer)<br/>Drop label, src_ip, dst_ip, src_port<br/>+12 Zeek flags/lengths/ratios/IANA cat"]

    D --> E["Step 4: Exploratory 5-Fold Stratified CV<br/>4 Families × Baseline / Balanced /<br/>SMOTE+RUS / MI SelectKBest(60)"]
    D --> F["Step 4.2: Nested Stratified CV<br/>(10 Outer × 3 Inner Folds, RandomizedSearchCV)"]

    subgraph FOLD ["Strictly Inside Every Training Fold (ImbPipeline)"]
        direction LR
        T1["Tree Branch (scale_numeric=False)<br/>Imputer → float32 + OHE (min_freq=10)<br/>DT & RandomForest"]
        T2["Scaled Branch (scale_numeric=True)<br/>Imputer → log1p → StandardScaler + OHE<br/>LogReg & MLP NeuralNet"]
    end

    F --> FOLD
    FOLD --> G["Step 5: 10-Fold Statistical Testing<br/>Friedman Omnibus + Pairwise Wilcoxon<br/>Holm-Bonferroni + 95% Bootstrap CI + OvR ROC"]
    G --> H["Champion Pipeline<br/>RandomForest Balanced (Tuned)<br/>n=200, max_features=0.25, depth=None"]

    H --> I["Step 6: Per-Class, SOC 2×2 Matrix,<br/>Error Analysis & Threshold-Moving"]
    H --> J["Bonus XAI & Live SOC Engine<br/>TreeSHAP · LIME · DT Rules<br/>classify_network_flow() (48–67 ms/flow)"]
```

---

## 3. Problem Formulation & Evaluation Metrics

### 3.1 Task Definition
Given a single Zeek-exported network flow summary $\mathbf{x} \in \mathbb{R}^d$, the classifier predicts its operational traffic category $y \in \{C_1, \dots, C_{10}\}$:
* **Benign (1):** `normal`
* **Attack Categories (9):** `backdoor`, `ddos`, `dos`, `injection`, `mitm`, `password`, `ransomware`, `scanning`, `xss`

The raw binary column `label` (`0` = benign, `1` = attack) is a deterministic projection of `type` and is dropped immediately to prevent trivial target leakage.

### 3.2 Metrics & Mathematical Formulation
Because `mitm` accounts for only **`0.55%`** of deduplicated flows ($\text{IR} = 40.38\times$), overall accuracy would mask severe minority-class failure. Using a One-vs-Rest (OvR) decomposition per class $C_i$:

$$\text{Precision}_i = \frac{TP_i}{TP_i + FP_i}, \qquad \text{Recall}_i = \frac{TP_i}{TP_i + FN_i}, \qquad F1_i = \frac{2 \cdot \text{Precision}_i \cdot \text{Recall}_i}{\text{Precision}_i + \text{Recall}_i}$$

* **Primary Metric — Macro-F1** (equal weight to rare `mitm` and frequent classes; initial project target $\ge 0.85$ without host IPs):
  $$\text{Macro-F1} = \frac{1}{K} \sum_{i=1}^{K} F1_i$$
* **Secondary Classification Metrics:**
  * **Weighted-F1:** $\dfrac{\sum_{i=1}^{K} n_i F1_i}{\sum_{i=1}^{K} n_i}$ (overall traffic-volume performance).
  * **Macro-Precision & Macro-Recall** (false alarm vs. missed intrusion trade-off).
  * **Rare-Class `MITM-F1`** (explicitly tracked across all CV stages).
  * **Multiclass OvR ROC-AUC** (threshold-independent ranking quality).
  * **Aggregated SOC Binary View** (`normal` vs. `any attack`: Detection Rate `TPR`, False Alarm Rate `FPR`, Binary `F1`).
* **Operational Metrics:** Tuning/Fit time, Inference (`Score`) time per outer fold, batch throughput (`flows/s`), and single-flow real-time XAI latency (`ms`).

---

## 4. Dataset Profile, EDA & Leakage Audits

The dataset is **`train_test_network.csv`** from the **UNSW Canberra `TON_IoT Network Dataset`**, captured in a medium-scale IoT/IIoT Edge–Fog–Cloud testbed (smart fridge, weather, Modbus, thermostat, GPS tracker, motion light, smart garage) subjected to 9 offensive Kali Linux attack scenarios, consolidated via **Zeek** from `conn.log` (11 cols), `dns.log` (8 cols), `ssl.log` (6 cols), `http.log` (10 cols), and `weird.log` (3 cols), plus 4 connection identifiers and 2 labels (`211,043` rows × `44` columns, `350.24 MB` in RAM).

### 4.1 Key Structural Constraints & Data Quality Findings
* **No Timestamps (`ts`):** Unlike full raw `TON_IoT` PCAP/Zeek logs, `train_test_network.csv` omits timestamps, framing the task as single-flow tabular classification rather than sliding-window time-series modeling.
* **Zeek Sentinel Sparsity (`'-'` ≠ `NaN`):** The dataset has **`0` true `NaN` values**, but **`22 / 42` predictive features** encode inactive protocol dissectors as `'-'` (`http_*`: `99.86%–99.99%`, `ssl_*`: `99.81%–99.99%`, `weird_*`: `99.83%–99.93%`, `dns_*`: `83.41%–83.49%`, `service`: `62.56%`). Treating `'-'` as an explicit `"not_applicable"` category preserves protocol-presence signal instead of distorting distributions with mode imputation.
* **Heavy Tails & Zero-Inflation (Outliers Retained):** Traffic counters show extreme right-skewness (`dst_ip_bytes`: `444.67`, `http_response_body_len`: `407.78`, `dst_pkts`: `291.12`, `missed_bytes`: `252.71`, `src_ip_bytes`: `165.66`, `duration`: `155.91`, `dst_bytes`: `113.94`, `src_bytes`: `101.37`) and up to `22.59%` IQR outliers (`duration`). Because extreme bursts characterize attacks (`dos`, `ddos`, `backdoor`), outliers are retained and compressed via `log1p` strictly inside scale-sensitive pipelines.
* **Monotonic Collinearity:** Strong redundancies exist between packet and byte counters (`src_pkts`–`src_ip_bytes`: $r=0.88, \rho=0.88$; `dst_pkts`–`dst_ip_bytes`: $r=0.51, \rho=0.98$) and protocol co-activation fields (`dns_qclass`–`dns_qtype`: $\rho=0.996$; `http_response_body_len`–`http_status_code`: $\rho=0.964$).

<p align="center">
  <img src="figures/step2_zeek_sentinel_sparsity.png" width="48%" alt="Zeek sentinel sparsity"/>
  <img src="figures/step2_numeric_distributions.png" width="50%" alt="Log-transformed numeric distributions"/>
</p>
<p align="center">
  <img src="figures/step2_correlation_heatmaps.png" width="88%" alt="Pearson vs Spearman correlation heatmaps"/>
</p>

### 4.2 Exact Deduplication & Class Imbalance (`190,474` Unique Flows)
Deduplicating across all 42 input features + `type` removed **`20,569` exact duplicates (`9.75%`)** with `0` label contradictions. Crucially, deduplication was performed **before** removing host IPs: stripping `src_ip`, `dst_ip`, and `src_port` produces `105,422` (`49.95%`) behavioral duplicates — expected for repetitive TCP SYN floods and port scans — so pre-drop exact deduplication eliminates cross-fold copy leakage while preserving natural attack frequencies.

| Class (`type`) | Deduplicated Count | Share (%) | Imbalance Ratio (`n_max / n_i`) | Approx. Samples / Fold (5-CV) |
| :--- | :---: | :---: | :---: | :---: |
| `normal` | 42,040 | 22.07% | 1.00× | 8,408 |
| `scanning` | 20,000 | 10.50% | 2.10× | 4,000 |
| `ddos` | 19,993 | 10.50% | 2.10× | 3,999 |
| `injection` | 19,964 | 10.48% | 2.11× | 3,993 |
| `password` | 19,861 | 10.43% | 2.12× | 3,972 |
| `dos` | 18,992 | 9.97% | 2.21× | 3,798 |
| `backdoor` | 18,711 | 9.82% | 2.25× | 3,742 |
| `xss` | 15,137 | 7.95% | 2.78× | 3,027 |
| `ransomware` | 14,735 | 7.74% | 2.85× | 2,947 |
| **`mitm`** *(rare bottleneck)* | **1,041** | **0.55%** | **40.38×** | **208** |
| **Total (Aggregated Binary)** | **190,474** | **100.00%** | `normal`: 42,040 (`22.07%`) · `attack`: 148,434 (`77.93%`) | — |

Exact duplicates were concentrated in `normal` (`7,960` removed), `ransomware` (`5,265` removed), and `xss` (`4,863` removed), whereas `scanning` (`0`) and `mitm` (`2`) were virtually unique.

<p align="center">
  <img src="figures/step2_1_class_imbalance.png" width="90%" alt="Class distribution and imbalance ratio"/>
</p>

### 4.3 Topological Endpoint Leakage Audit
Auditing host IP purity across the deduplicated dataset exposed severe lab-topology shortcut risk:

| Identifier | Unique Hosts | Mean IP Class Purity | Overall Single-Class Concentration | Notable Testbed Examples | Decision |
| :--- | :---: | :---: | :---: | :--- | :---: |
| `src_ip` | 51 | **96.3%** | **62.11%** | `192.168.1.152`: 15,108/15,110 `normal`; `192.168.1.32`: 7,858 `scanning` + 14,544 `xss`; `192.168.1.33`: 7,191/7,284 `ransomware` | **Dropped a priori** |
| `dst_ip` | 753 | **97.6%** | **62.69%** | Fixed target/victim hosts map deterministically to lab attacks | **Dropped a priori** |
| `src_port` | Ephemeral | — | — | Session/client-specific port allocation artifact | **Dropped a priori** |
| `dst_port` | Service-level | — | — | Standard service ports (`80`/`443`/`8080`, `53`, `445`, `4444`) | **Retained + categorized** |

---

## 5. Two-Layer Anti-Leakage Preprocessing Architecture

Every transformation is cleanly separated into a **stateless domain layer** and a **stateful fold-isolated `ColumnTransformer`** encapsulated inside `imblearn.pipeline.Pipeline` (`ImbPipeline`):

### Layer 1 — Stateless Domain Feature Engineering (`ZeekDomainFeatureEngineer`, 46 Features)
* **Dropped Identifiers & High-Cardinality Strings (8):** `src_ip`, `dst_ip`, `src_port`, `dns_query`, `http_uri`, `http_user_agent`, `ssl_subject`, `ssl_issuer`.
* **Type & Sentinel Hygiene:** Casts `http_trans_depth` (`'-'` → `0`) to `float32`; replaces `'-'` across 19 categorical columns with `"not_applicable"`.
* **12 Engineered Generalizable Zeek Features:**

| Group | Engineered Feature(s) | Definition / Rationale |
| :--- | :--- | :--- |
| **Protocol Activation Flags (4)** | `has_dns`, `has_ssl`, `has_http`, `has_weird` | Binary `1/0` indicators capturing whether each Zeek dissector logged activity, independent of payload strings. |
| **Structural Text Metrics (4)** | `dns_query_len`, `dns_num_labels`, `http_uri_len`, `http_ua_len` | Character length and subdomain label count (`0` when `'-'`), retaining anomaly signals without memorizing lab hostnames/URIs. |
| **Flow-Rate Ratios (3)** | `bytes_per_src_pkt`, `bytes_per_dst_pkt`, `pkt_ratio` | Laplace-smoothed ratios: $\frac{\text{src\_ip\_bytes}}{\text{src\_pkts}+1}$, $\frac{\text{dst\_ip\_bytes}}{\text{dst\_pkts}+1}$, $\frac{\text{src\_pkts}+1}{\text{dst\_pkts}+1}$ capturing payload density and request/response asymmetry. |
| **Port Range Category (1)** | `dst_port_category` | IANA service tier: `well_known` (`≤1023`), `registered` (`1024–49151`), `ephemeral` (`≥49152`). |

### Layer 2 — Fold-Isolated `ColumnTransformer` (`107` Dense `float32` Features)
| Pipeline Branch | Target Model Families | Numeric Processing (23 cols) | Binary (4) & Categorical (19) | Memory / Fold |
| :--- | :--- | :--- | :--- | :---: |
| **`scale_numeric=False`** | `DecisionTree`, `RandomForest` | `SimpleImputer(fill=0.0)` → `float32` (**no scaling** — orthogonal splits $x_j \le \theta$ are invariant to monotonic transforms) | Binary passthrough; `OneHotEncoder(min_frequency=10, handle_unknown='ignore', sparse_output=False, float32)` | `62.20 MB` |
| **`scale_numeric=True`** | `LogisticRegression`, `MLPClassifier` | `SimpleImputer(fill=0.0)` → **`log1p`** on 16 skewed cols → **`StandardScaler`** → `float32` | Same `OneHotEncoder` (keeps binary/OHE in `{0, 1}`) | `62.20 MB` |

**Fold 0 Anti-Leakage Sanity Verification:** `0 NaN`, `0 Inf`; scaled numeric training columns achieved $\mu_{\text{train}} = 0.0000,\; \sigma_{\text{train}} = 1.0000$, while the untouched validation fold measured $\mu_{\text{val}} = 0.0008$.

---

## 6. Experimental Protocol & Exploratory 5-Fold Benchmark

Four distinct model families from the course syllabus were first compared via **`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`** across 10 configurations covering natural baselines, cost-sensitive weighting (`class_weight='balanced'`), targeted fold-internal resampling (`RandomUnderSampler` `normal → 20,000` + `SMOTE` `mitm → 5,000`), and supervised Mutual Information feature selection (`SelectKBest(mutual_info_classif, k=60)`):

1. **`LogisticRegression` (scaled):** L2-regularized multinomial baseline (`lbfgs`, `max_iter=1000`).
2. **`DecisionTreeClassifier` (unscaled):** Greedy top-down Gini impurity partitioning.
3. **`RandomForestClassifier` (unscaled):** 100-tree bootstrap ensemble with random feature subsampling ($\lfloor\sqrt{d}\rfloor$).
4. **`MLPClassifier` (scaled):** `(128, 64)` ReLU feed-forward neural network (`adam`, `batch_size=256`, `max_iter=40`, internal `early_stopping=True` carving 10% out of the training fold only).

<p align="center">
  <img src="figures/step4_cv_exploration_comparison.png" width="96%" alt="Step 4 exploratory 5-fold CV comparison"/>
</p>

### Key Exploratory Findings (Step 4A & 4B)
* **All 4 families surpass the Step 0 target (`Macro-F1 ≥ 0.85`) without host IPs.** Highlighted 5-fold results:
  * **`RandomForest (Balanced)`:** Best overall balance — **`Macro-F1 = 0.9635 ± 0.0010`**, **`Weighted-F1 = 0.9861`**, **`MITM-F1 = 0.7618`** (`~5.7–6.1s/fold` training).
  * **Variance Reduction via Bagging:** Moving from `DecisionTree (Baseline)` (`0.9593 ± 0.0016`, `MITM-F1 = 0.7294`) to `RandomForest (Baseline)` (`0.9632 ± 0.0010`, `MITM-F1 = 0.7569`) cuts fold standard deviation by **`37.5%`** and boosts rare-class `MITM-F1` by **`+2.75` pp**.
  * **Non-Linearity Matters:** `MLP NeuralNet (Baseline)` (`0.9501 ± 0.0051`, `ROC-AUC = 0.9988`) strongly outperforms linear `LogisticRegression (Baseline)` (`0.9035 ± 0.0024`, `MITM-F1 = 0.5056`).
* **Why `SMOTE + RandomUnderSampler` Hurt `Macro-F1` (and Why Cost-Sensitive RF Won):**
  * Targeted resampling consistently **boosted Macro-Recall** (`0.9672 → 0.9741` on RF; `0.9587 → 0.9725` on MLP) **at the expense of Macro-Precision** (`0.9598 → 0.9540` on RF; `0.9440 → 0.9326` on MLP).
  * *Root cause:* Euclidean linear interpolation in `SMOTE` synthesizes fractional points across discrete/one-hot Zeek protocol indicators inside overlapping attack regions, creating false alarms. Similarly, `class_weight='balanced'` on linear `LogisticRegression` cannot cleanly isolate `mitm` under a ~40× loss penalty. By contrast, `RandomForest (Balanced)` applies class weights **locally inside axis-aligned Gini splits** without fabricating synthetic records.
* **Mutual Information Feature Selection Ablation:** Retaining only `60 / 107` features (`56%`) via fold-internal `SelectKBest(mutual_info_classif)` maintained full score (`0.9637 ± 0.0007`), confirming feature redundancy, but added ~`+62–68s/fold` of $k$-NN MI estimation overhead; the full `107`-feature set was therefore kept for fast Nested CV tuning.

---

## 7. Hyperparameter Optimization (`10×3` Nested Stratified CV)

To prevent hyperparameter selection bias, all four families underwent **Nested Stratified Cross-Validation**: an **outer 10-fold CV** provides untouched test folds for unbiased estimation and statistical testing, while an **inner 3-fold `RandomizedSearchCV`** optimizes `f1_macro` strictly inside each outer training partition (`refit=True`, `1,030` total pipeline fits across all models).

| Model Family | Search Space (`n_iter` / outer fold) | Modal Best Hyperparameters | Selection Stability | Total Nested Runtime |
| :--- | :--- | :--- | :---: | :---: |
| **`LogisticRegression (Tuned)`** | `C ∈ {0.05, 0.2, 1.0, 5.0, 10.0}`, `tol ∈ {1e-3, 1e-4}` (`n_iter=6`) | `C=10.0, tol=1e-4` | **7/10** folds | `2,131.4s` |
| **`DecisionTree (Tuned)`** | `criterion ∈ {gini, entropy}`, `max_depth ∈ {15, 25, 35, None}`, `min_samples_split ∈ {2, 10, 25}`, `min_samples_leaf ∈ {1, 2, 5, 10}` (`n_iter=12`) | `criterion='gini', max_depth=15, min_samples_leaf=1, min_samples_split=2` | 2/10 folds | `396.8s` |
| **`RandomForest Balanced (Tuned)`** | `n_estimators ∈ {100, 150, 200}`, `max_depth ∈ {20, 30, None}`, `min_samples_leaf ∈ {1, 2, 4}`, `max_features ∈ {'sqrt', 0.25}` (`n_iter=10`) | **`n_estimators=200, max_features=0.25, max_depth=None, min_samples_leaf=1`** | 2/10 folds | `2,005.6s` |
| **`MLP NeuralNet (Tuned)`** | `hidden_layer_sizes ∈ {(128,64), (256,128), (128,64,32)}`, `alpha ∈ {1e-4, 1e-3, 1e-2}`, `learning_rate_init ∈ {1e-3, 5e-4}` (`n_iter=5`) | `hidden_layer_sizes=(256,128), alpha=1e-4, lr_init=1e-3` | 2/10 folds | `6,018.0s` |

*Convergence note:* Isolated `ConvergenceWarning` events on `LogisticRegression` (`C=10.0`, `max_iter=1000`) and `MLPClassifier` (`max_iter=30`) stem from tight gradient-norm tolerances on 107 features rather than instability, reflected in tight outer-fold standard deviations (`≤ 0.0063`).

---

## 8. Statistical Evaluation & Model Selection

### 8.1 10-Fold Outer Nested CV Performance & Efficiency Table
*(Each outer validation fold holds $\approx 19,047$ unseen flows. Note that `Nested_Tuning_Fit_s` measures the entire 3-fold inner `RandomizedSearchCV` + refit per outer fold; a **single final fit** of the champion pipeline on 80% of the data — `152,379` flows — takes only **`16.77s`**.)*

| Model | Macro-F1 (Mean ± Std) | Macro-F1 (Median) | Weighted-F1 | Macro-Prec | Macro-Rec | MITM-F1 (Mean ± Std) | ROC-AUC (OvR) | Nested Tuning+Fit | Score Time / Fold | Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LogisticRegression (Tuned)`** | `0.9138 ± 0.0063` | `0.9149` | `0.9575 ± 0.0028` | `0.9150` | `0.9142` | `0.5381 ± 0.0412` | `0.9948` | `212.77s` | `0.198s` | `96,145 flows/s` |
| **`DecisionTree (Tuned)`** | `0.9588 ± 0.0045` | `0.9578` | `0.9855 ± 0.0007` | `0.9554` | `0.9628` | `0.7158 ± 0.0414` | `0.9901` | `39.36s` | `0.178s` | `106,715 flows/s` |
| **`RandomForest Balanced (Tuned)`** 🏆 | **`0.9637 ± 0.0037`** | **`0.9632`** | **`0.9866 ± 0.0009`** | **`0.9581`** | **`0.9711`** | **`0.7591 ± 0.0340`** | `0.9984` | `200.08s` | `0.325s` | **`58,545 flows/s`** |
| **`MLP NeuralNet (Tuned)`** | `0.9514 ± 0.0055` | `0.9531` | `0.9807 ± 0.0009` | `0.9443` | `0.9613` | `0.6926 ± 0.0519` | **`0.9990`** | `600.87s` | `0.777s` | `24,515 flows/s` |

<p align="center">
  <img src="figures/step5_10fold_boxplots.png" width="49%" alt="10-fold outer CV score distributions"/>
  <img src="figures/step5_wilcoxon_and_tradeoff.png" width="49%" alt="Wilcoxon Holm matrix and operational trade-off"/>
</p>

### 8.2 Non-Parametric Statistical Significance (Friedman + Pairwise Wilcoxon–Holm)
Because CV fold scores share overlapping training partitions and $K=10$ is small, normality and independence assumptions of Student's $t$-test do not hold. We apply the **omnibus Friedman test**, followed by two-sided **Wilcoxon signed-rank tests** across all $\binom{4}{2}=6$ pairs with **10,000-resample non-parametric bootstrap 95% CIs** and **Holm–Bonferroni step-down adjustment** ($\alpha = 0.05$).

**Primary Metric — `Macro-F1`:** Friedman $\chi^2_F = 28.9200$, $p = 2.3278 \times 10^{-6}$ (**Reject $H_0$**).

| Model A vs. Model B | Mean Diff (A − B) | Median Diff (A − B) | 95% Bootstrap CI | Wins (A/B) | $W$ | $p_{\text{raw}}$ | $p_{\text{holm}}$ | Significant ($\alpha=0.05$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LogReg vs. DecisionTree | `-0.0450` | `-0.0443` | `[-0.0489, -0.0414]` | `0/10` | `0.0` | `0.0020` | **`0.0117`** | ✅ True |
| LogReg vs. **RF (Balanced)** | `-0.0499` | `-0.0490` | `[-0.0538, -0.0466]` | `0/10` | `0.0` | `0.0020` | **`0.0117`** | ✅ True |
| LogReg vs. MLP Net | `-0.0376` | `-0.0372` | `[-0.0426, -0.0333]` | `0/10` | `0.0` | `0.0020` | **`0.0117`** | ✅ True |
| DecisionTree vs. **RF (Balanced)** | `-0.0049` | `-0.0054` | `[-0.0063, -0.0033]` | `1/9` | `1.0` | `0.0039` | **`0.0117`** | ✅ True |
| DecisionTree vs. MLP Net | `+0.0074` | `+0.0063` | `[+0.0040, +0.0114]` | `10/0` | `0.0` | `0.0020` | **`0.0117`** | ✅ True |
| **RF (Balanced)** vs. MLP Net | **`+0.0123`** | **`+0.0121`** | **`[+0.0099, +0.0149]`** | **`10/0`** | `0.0` | `0.0020` | **`0.0117`** | ✅ True |

This establishes the strict statistically significant ranking:

$$\text{RF (Balanced)}\;(0.9637) \;\succ\; \text{DecisionTree}\;(0.9588) \;\succ\; \text{MLP Net}\;(0.9514) \;\succ\; \text{LogReg}\;(0.9138)$$

**Rare Attack Class — `MITM-F1`:** Friedman $\chi^2_F = 25.5600$, $p = 1.1790 \times 10^{-5}$ (**Reject $H_0$**).

| Model A vs. Model B | Mean Diff (A − B) | Median Diff (A − B) | 95% Bootstrap CI | Wins (A/B) | $W$ | $p_{\text{raw}}$ | $p_{\text{holm}}$ | Significant ($\alpha=0.05$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LogReg vs. DecisionTree | `-0.1777` | `-0.1820` | `[-0.2061, -0.1492]` | `0/10` | `0.0` | `0.0020` | **`0.0117`** | ✅ True |
| LogReg vs. **RF (Balanced)** | `-0.2210` | `-0.2232` | `[-0.2445, -0.1992]` | `0/10` | `0.0` | `0.0020` | **`0.0117`** | ✅ True |
| LogReg vs. MLP Net | `-0.1545` | `-0.1539` | `[-0.1869, -0.1262]` | `0/10` | `0.0` | `0.0020` | **`0.0117`** | ✅ True |
| DecisionTree vs. **RF (Balanced)** | `-0.0433` | `-0.0464` | `[-0.0587, -0.0264]` | `1/9` | `1.0` | `0.0039` | **`0.0117`** | ✅ True |
| DecisionTree vs. MLP Net | `+0.0232` | `+0.0083` | `[-0.0105, +0.0615]` | `6/4` | `20.0` | `0.4922` | `0.4922` | ❌ False |
| **RF (Balanced)** vs. MLP Net | **`+0.0665`** | **`+0.0619`** | **`[+0.0444, +0.0913]`** | **`10/0`** | `0.0` | `0.0020` | **`0.0117`** | ✅ True |

### 8.3 Threshold-Independent ROC-AUC vs. Hard `argmax` Classification
While **`MLP Net`** edges **`RF (Balanced)`** on `ROC-AUC OvR` (`0.9990` vs. `0.9984`) and **`DecisionTree`** scores lowest (`0.9901` — below `LogReg`'s `0.9948` — due to coarse step-like leaf probability estimates), `RF (Balanced)` wins decisively under hard `argmax` classification on `Macro-F1` and `MITM-F1`. For the champion model, `backdoor` and `ransomware` reach `AUC = 1.0000`, `mitm` reaches `0.9925`, and all remaining classes sit at or above `0.998`.

<p align="center">
  <img src="figures/step5_multiclass_roc_curves.png" width="96%" alt="Multiclass OvR ROC curves"/>
</p>

---

## 9. Per-Class Results, SOC Binary View & Error Analysis

### 9.1 Out-of-Fold Classification Report — `RandomForest Balanced (Tuned)` (`190,474` Flows)

| Class | Precision | Recall | F1-Score | Support | Error Rate (`1 − Recall`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `backdoor` | 0.9997 | 0.9995 | **0.9996** | 18,711 | 0.05% |
| `ransomware` | 0.9986 | 0.9997 | **0.9991** | 14,735 | 0.03% |
| `normal` | 0.9980 | 0.9965 | **0.9972** | 42,040 | 0.35% |
| `password` | 0.9942 | 0.9916 | **0.9929** | 19,861 | 0.84% |
| `scanning` | 0.9885 | 0.9882 | **0.9883** | 20,000 | 1.18% |
| `dos` | 0.9878 | 0.9819 | **0.9848** | 18,992 | 1.81% |
| `ddos` | 0.9833 | 0.9806 | **0.9819** | 19,993 | 1.94% |
| `injection` | 0.9702 | 0.9677 | **0.9690** | 19,964 | 3.23% |
| `xss` | 0.9616 | 0.9689 | **0.9652** | 15,137 | 3.11% |
| `mitm` *(rare)* | 0.6940 | **0.8367** | **0.7587** | 1,041 | 16.33% |

**Aggregated SOC Binary Detection View (`normal` vs. `any attack`):**
* **Attacks Detected (`TP`):** `148,348` · **Missed Attacks (`FN`):** `86` → **Detection Rate (`TPR`) = `99.94%`**
* **Normal Cleared (`TN`):** `41,891` · **False Alarms (`FP`):** `149` → **False Alarm Rate (`FPR`) = `0.35%`**
* **Binary Precision:** `99.90%` · **Binary F1-Score:** **`0.9992`**
* Out of **`2,584` total multiclass errors (`1.36%`)**, **`2,349` (`90.9%`) are inter-attack confusions** — meaning an intrusion alert is still raised even when the sub-category is mislabeled.

<p align="center">
  <img src="figures/step6_confusion_matrices.png" width="96%" alt="10x10 and 2x2 SOC confusion matrices"/>
</p>

### 9.2 Root-Cause Error Analysis (Top-10 Confusion Pairs)

| Rank | True Class → Predicted Class | Error Count | % of True Class | % of All Errors | Operational Root Cause |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | `injection → xss` | 357 | 1.79% | **13.82%** | HTTP payload overlap (`80`/`8080`); Zeek headers omit SQL vs. `<script>` content. |
| 2 | `xss → injection` | 331 | 2.19% | **12.81%** | Symmetric HTTP exploit overlap (`688` combined = **`26.63%`** of all errors). |
| 3 | `ddos → xss` | 200 | 1.00% | 7.74% | Short HTTP-layer flood flows resembling web requests. |
| 4 | `injection → ddos` | 152 | 0.76% | 5.88% | Repeated short web-attack bursts. |
| 5 | `dos → mitm` | 144 | 0.76% | 5.57% | `class_weight='balanced'` pulls ambiguous boundary flows toward rare `mitm`. |
| 6 | `ddos → injection` | 143 | 0.72% | 5.53% | HTTP-based volumetric requests. |
| 7 | `dos → scanning` | 135 | 0.71% | 5.22% | Short-duration connection probes. |
| 8 | `xss → ddos` | 131 | 0.87% | 5.07% | High-rate automated XSS payloads. |
| 9 | `scanning → dos` | 129 | 0.64% | 4.99% | Bursty TCP sweeps. |
| 10 | `password → mitm` | 100 | 0.50% | 3.87% | Multi-packet authentication sessions intersecting `mitm` weighted boundary. |

**Protocol Profile of `mitm` — Correctly Detected (`871`) vs. Missed (`170`):**

| Attribute | Detected `mitm` Mean (`n=871`) | Missed `mitm` Mean (`n=170`) | Interpretation |
| :--- | :---: | :---: | :--- |
| `has_dns` | `0.522` | `0.571` | Both subsets heavily involve DNS traffic. |
| `has_ssl` / `has_http` / `has_weird` | `0.000` / `0.000` / `0.000` | `0.000` / `0.000` / `0.000` | No explicit SSL/HTTP/weird dissector cues. |
| `duration` (s) | **`30.145`** | `17.623` | Missed flows are nearly **half as long**. |
| `src_bytes` | **`17,096.35`** | `1,545.61` | Missed flows carry **>11× fewer outbound bytes**, mimicking short benign/DNS sessions. |
| `dst_bytes` | `4,649.13` | `4,757.31` | Nearly identical inbound volume. |

### 9.3 Error Mitigation: Confidence Escalation & Threshold-Moving
* **Confidence-Based Escalation (`τ_conf = 0.80`):** Correct predictions show mean max probability **`0.9935`** (median **`1.0000`**), whereas misclassified flows drop to **`0.7115`** (median **`0.6869`**). Routing flows with $\max_c \hat{P}(y=c \mid \mathbf{x}) < 0.80$ to Deep Packet Inspection (DPI) flags ambiguous traffic without slowing automated triage.
* **Post-Hoc Threshold-Moving on $\hat{P}(\text{mitm} \mid \mathbf{x})$:** Sweeping $\tau \in [0.05, 0.50]$ confirms that $\tau \approx 0.49$ already maximizes `MITM-F1` (`0.7587`, `Macro-F1 = 0.9637`); lowering $\tau$ to **`0.15–0.20`** pushes `mitm` recall above **`90%`** when zero-miss sensitivity is prioritized over triage volume (in production, $\tau$ should be calibrated on a dedicated held-out validation slice).

<p align="center">
  <img src="figures/step6_error_analysis_and_mitigation.png" width="96%" alt="Confidence distribution and MITM threshold-moving"/>
</p>

---

## 10. Comparison with the Scientific Literature

| Reference Study | Dataset & Evaluation Protocol | IPs & Duplicates | Reported Best Findings | Comparison with This Work |
| :--- | :--- | :--- | :--- | :--- |
| **Moustafa (2021)** *Sustainable Cities and Society*, 72, 102994 | Official `TON_IoT Network` benchmark (`train_test_network.csv`, 10 classes); standard train/test split (RF, CART, GBM, NB, DNN). | Retains raw testbed IP/port schema and duplicate records. | **Random Forest** leads multiclass detection (~99% overall Acc/F1), beating NB and linear baselines. | Matches our ranking ($\text{RF} \succ \text{DT} \succ \text{MLP} \succ \text{LogReg}$). Our slightly lower `Weighted-F1` (`0.9866`) and `Macro-F1` (`0.9637`) reflect strict IP removal and deduplication. |
| **Alsaedi et al. (2020)** *IEEE Access*, 8, 165130–165150 | Introduces `TON_IoT` Edge–Fog–Cloud testbed; benchmarks 7 ML models + LSTM across IoT subsets. | Standard benchmark splits; binary vs. multiclass `type`. | **Tree ensembles (RF / CART)** consistently beat LR, LDA, and NB on IoT attack types. | Aligns with our finding that axis-aligned splits capture heterogeneous Zeek rules far better than linear hyperplanes (`LogReg`: `0.9138`). |
| **Booij et al. (2022)** *IEEE Internet of Things Journal*, 9(1), 485–496 | Audits Zeek/Bro heterogeneity and cross-environment generalization on `TON_IoT`. | Explicitly warns against host-address overfitting and dataset artifacts. | RF dominates same-testbed tests, but unsanitized lab identifiers degrade cross-lab generalization. | Directly motivates our Step 2.2 IP purity audit (`96.3%–97.6%`) and a priori removal of `src_ip`, `dst_ip`, `src_port`. |
| **Sarhan et al. (2022)** *Big Data Research*, 30, 100359 | Standardized IP-free flow sets across `TON_IoT`, `BoT-IoT`, and `CSE-CIC-IDS2018` with **SHAP** XAI. | Strips IPs and socket IDs for behavioral generalization. | Tree ensembles (RF / Extra Trees) generalize well with interpretable SHAP drivers. | Shares the IP-free philosophy, extended here with Zeek activation flags, `10×3` Nested CV, and Holm-adjusted statistical tests. |
| **This Study (2026)** | Deduplicated `TON_IoT Network` (`190,474` flows, 10 classes); **`10×3` Nested CV** + Friedman/Wilcoxon–Holm. | **Strict anti-leakage:** drops `label`, `src_ip`, `dst_ip`, `src_port` + `20,569` exact duplicates. | **`RandomForest Balanced (Tuned)`**: **`0.9637` Macro-F1**, **`0.9866` Weighted-F1**, **`0.9984` ROC-AUC**. | Removes duplicate cross-fold leakage and lab IP memorization while keeping near-literature detection accuracy. |

---

## 11. Explainability (XAI): `TreeSHAP`, `LIME` & White-Box Rules

To evaluate transparency, the champion pipeline was fitted on an **80/20 stratified hold-out split** (`152,379` train in **`16.77s`**, `38,095` untouched test flows) and analyzed across three complementary XAI paradigms:

### 11.1 Global & Rare-Class `TreeSHAP` (`500` Stratified Unseen Test Flows, `127.85s`)
* **Engineered Features Lead Globally:** Our engineered flow ratio **`bytes_per_src_pkt` ranks #1 overall** across all 10 classes, followed by `dst_port`, `src_ip_bytes`, `conn_state_REJ`, `duration`, `src_bytes`, `dst_ip_bytes`, `service_http`, and `bytes_per_dst_pkt` — with `pkt_ratio` and `dst_port_category_well_known` also inside the Top-18.
* **Rare `mitm` Beeswarm Drivers:** `mitm` classification is primarily driven by non-HTTP connections (`service_http = 0`), active recursive DNS (`dns_RA_T = 1`), non-rejected states (`conn_state_REJ = 0`), and high response byte ratios (`dst_ip_bytes`, `bytes_per_dst_pkt`).

<p align="center">
  <img src="figures/bonus_shap_global_and_mitm.png" width="96%" alt="Global multiclass SHAP and MITM beeswarm"/>
</p>

### 11.2 White-Box `DecisionTree` Rules (Top 3 Split Levels)
An interpretable `max_depth=3` Gini tree independently selects our engineered ratios right at the root and first split levels:

```text
|--- pkt_ratio <= 2.85
|   |--- conn_state_REJ <= 0.50
|   |   |--- dst_port <= 443.50   --->  class: injection
|   |   |--- dst_port >  443.50   --->  class: ransomware
|   |--- conn_state_REJ >  0.50
|   |   |--- src_ip_bytes <= 42.00 ---> class: dos
|   |   |--- src_ip_bytes >  42.00 ---> class: backdoor
|--- pkt_ratio >  2.85
|   |--- bytes_per_src_pkt <= 39.66
|   |   |--- src_ip_bytes <= 188.00 --> class: normal
|   |   |--- src_ip_bytes >  188.00 --> class: dos
|   |--- bytes_per_src_pkt >  39.66
|   |   |--- duration <= 0.42       --> class: normal
|   |   |--- duration >  0.42       --> class: normal
```

### 11.3 Local Dual-Framework Comparison (`TreeSHAP` vs. `LIME` on Unseen `mitm` Flow `#18`)
Explaining the exact same unseen hold-out `mitm` flow (**$\hat{P}(\text{mitm} \mid \mathbf{x}) = 0.9050$**):
* **`TreeSHAP`** computes exact path-dependent Shapley attributions across all 200 trees, highlighting `dst_ip_bytes = 242.00`, `bytes_per_dst_pkt = 80.67`, `service_http = 0.00`, `dst_bytes = 186.00`, `dns_RA_T = 1.00`, and `conn_state_REJ = 0.00`.
* **`LIME`** (`num_samples=2000`, `15k`-row background) agrees on key active cues (`conn_state_REJ <= 0.00`, `dns_RA_T > 0.00`, `dst_ip_bytes > 216.00`), while exhibiting negative surrogate weights on absent one-hot flags (`has_ssl <= 0.00`, `http_trans_depth <= 0.00`) due to local linear perturbation variance in 107-D one-hot space.

<p align="center">
  <img src="figures/bonus_local_shap_vs_lime.png" width="96%" alt="Local TreeSHAP vs LIME comparison"/>
</p>

---

## 12. Real-Time SOC Triage Prototype

`classify_network_flow(raw_flow, explain_top_k=5)` accepts a raw Zeek telemetry dictionary (including unseen host IP addresses and `'-'` sentinels), runs the end-to-end pipeline, enforces the Step 6.1 confidence threshold (`τ_conf = 0.80`), logs latency in milliseconds, and returns top-5 local SHAP drivers.

| Scenario | Sample Flow (IPs ignored by model) | True Class | Prediction | Confidence | End-to-End Latency (Pred + SHAP) | Automated SOC Action | Top SHAP Drivers |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **Unseen Hold-Out #1** | `192.168.1.79 → 192.168.1.255:15600` (`udp`, `S0`) | `normal` | `normal` | `100.00%` | `57.92 ms` | `PASS (Benign Traffic)` | `dst_port=15600`, `proto_udp=1`, `proto_tcp=0` |
| **Unseen Hold-Out #2** | `192.168.1.193 → 192.168.1.33:80` (`tcp`, `REJ`) | `backdoor` | `backdoor` | `100.00%` | `49.65 ms` | `BLOCK & ALERT SOC` | `src_ip_bytes=48`, `bytes_per_src_pkt=24`, `conn_state_REJ=1` |
| **Unseen Hold-Out #3** | `192.168.1.31 → 192.0.76.3:443` (`tcp`, `SF`) | `mitm` | `mitm` | `77.00%` | `66.82 ms` | **`ESCALATE TO DPI`** (`<0.80`) | `service_http=0`, `src_bytes=1147`, `src_ip_bytes=2179` |
| **Custom Ambiguous Flow** | `10.0.0.99 → 192.168.1.250:4444` (`tcp`, `SF`) | *synthetic* | `dos` | `41.00%` | `47.95 ms` | **`ESCALATE TO DPI`** (`<0.80`) | `src_bytes=1850`, `src_pkts=18`, `bytes_per_src_pkt=135.26` |

*(Batch inference without per-flow SHAP runs at **`58,545 flows/s`** on CPU — `0.325s` per `~19,047` flows.)*

---

## 13. Limitations & Future Work

### Current Limitations
1. **Single-Flow Scope:** Because `train_test_network.csv` lacks timestamps (`ts`), the detector analyzes isolated flows and cannot observe multi-flow temporal burst patterns over sliding windows $\Delta t$.
2. **Header-Only Application Visibility:** Zeek flow summaries exclude raw HTTP/TLS payloads, creating residual overlap between `injection` and `xss` (`26.63%` of errors) and short, low-byte `mitm` sessions.
3. **Single-Testbed Domain:** Even after removing host IP addresses, all telemetry originates from UNSW Canberra's lab environment; deployment on heterogeneous production networks may still encounter distribution shift.

### Planned Next Steps
* **Temporal Window Aggregation:** Engineer sliding-window behavioral counters (connection rate, unique `dst_port` fan-out, byte variance over $\Delta t$) on full timestamped PCAP/Zeek logs to better separate short-lived `mitm` flows.
* **Privacy-Preserving Application Metadata:** Integrate TLS fingerprints (`JA3`/`JA4`) and structured HTTP header anomaly cues to disambiguate `injection` vs. `xss` without full payload decryption.
* **Cross-Dataset Generalization & Drift Monitoring:** Evaluate the IP-free pipeline on `CSE-CIC-IDS2018` and `BoT-IoT` under harmonized NetFlow/Zeek schemas, pairing the `τ_conf = 0.80` escalation gate with periodic drift-triggered retraining.

---

## 14. Reproducibility & Quick Start

### 14.1 Environment Setup
```bash
git clone [https://github.com/Giovanni-Del-Bianco/ton-iot-nids-multiclass.git](https://github.com/Giovanni-Del-Bianco/ton-iot-nids-multiclass.git)
cd ton-iot-nids-multiclass

conda create -n ai4c_toniot python=3.10 -y
conda activate ai4c_toniot
pip install -r requirements.txt
```

### 14.2 Download Dataset
Download **`train_test_network.csv`** from the [UNSW Canberra TON_IoT portal](https://research.unsw.edu.au/projects/toniot-datasets) and place it in `data/train_test_network.csv` (see `data/README.md`).

### 14.3 Run the Notebook
```bash
jupyter lab notebooks/TON_IoT_NIDS_Multiclass.ipynb
```
* **Quick sanity run:** Set `FAST_DEBUG = True` in Step -1 (`In[2]`) to verify the entire pipeline on a 10% stratified subsample in minutes.
* **Full reproducible run:** Keep `FAST_DEBUG = False` (`SEED = 42`, `N_JOBS = 6`). Step 4.2 (`10×3` Nested CV) runs in `~2.9 hours` on a multi-core laptop CPU (`20` logical cores / `16 GB RAM` tested) and persists results to `models/step4_2_nested_cv_artifacts.joblib`; the final champion pipeline is saved to `models/champion_rf_pipeline.joblib`.

### 14.4 Inference Snippet Using the Saved Pipeline
```python
import joblib
import pandas as pd

bundle = joblib.load("models/champion_rf_pipeline.joblib")
pipe = bundle["pipeline"]
class_names = bundle["class_names"]
tau_conf = bundle["confidence_escalation_threshold"]  # 0.80

df_flow = pd.DataFrame([raw_zeek_flow_dict])[bundle["raw_columns"]]
proba = pipe.predict_proba(df_flow)[0]
pred_class = class_names[proba.argmax()]
conf = float(proba.max())
print(f"{pred_class} ({conf:.2%}) | DPI Escalation: {conf < tau_conf}")
```

---

## 15. Repository Architecture

```text
ton-iot-nids-multiclass/
├── data/
│   ├── README.md                              # Official download & schema verification guide
│   └── train_test_network.csv                 # Local only (excluded via .gitignore)
├── figures/                                   # 12 publication-ready plots (300 DPI)
│   ├── step2_zeek_sentinel_sparsity.png
│   ├── step2_numeric_distributions.png
│   ├── step2_correlation_heatmaps.png
│   ├── step2_1_class_imbalance.png
│   ├── step4_cv_exploration_comparison.png
│   ├── step5_10fold_boxplots.png
│   ├── step5_wilcoxon_and_tradeoff.png
│   ├── step5_multiclass_roc_curves.png
│   ├── step6_confusion_matrices.png
│   ├── step6_error_analysis_and_mitigation.png
│   ├── bonus_shap_global_and_mitm.png
│   └── bonus_local_shap_vs_lime.png
├── models/
│   ├── README.md                              # Artifact descriptions
│   ├── step4_2_nested_cv_artifacts.joblib     # Generated by Step 4.2 (git-ignored)
│   └── champion_rf_pipeline.joblib            # Generated by Bonus Step (git-ignored)
├── notebooks/
│   └── TON_IoT_NIDS_Multiclass.ipynb          # Complete executed notebook (In[1]–In[20])
├── slides/
│   └── TON_IoT_NIDS_Presentation.pdf          # Final 16-slide exam presentation
├── .gitignore
├── LICENSE                                    # MIT License
├── README.md
└── requirements.txt
```

---

## 16. References, Contributors & License

### References
1. **UNSW Canberra Cyber Range Lab** — *The TON_IoT Datasets*. Available at: https://research.unsw.edu.au/projects/toniot-datasets
2. **Moustafa, N. (2021).** *A new distributed architecture for evaluating AI-based security systems at the edge: Network TON_IoT datasets.* Sustainable Cities and Society, 72, 102994. DOI: `10.1016/j.scs.2021.102994`
3. **Alsaedi, A., Moustafa, N., Tari, Z., Mahmood, A., & Anwar, A. (2020).** *TON_IoT Telemetry Dataset: A New Generation Dataset of IoT and IIoT for Data-Driven Intrusion Detection Systems.* IEEE Access, 8, 165130–165150. DOI: `10.1109/ACCESS.2020.3022862`
4. **Booij, T. M., Chiscop, I., Meeuwissen, E., Moustafa, N., & den Hartog, F. T. H. (2022).** *ToN_IoT: The Role of Heterogeneity and the Need for Standardization of Features and Attack Types in IoT Network Intrusion Data Sets.* IEEE Internet of Things Journal, 9(1), 485–496. DOI: `10.1109/JIOT.2021.3085194`
5. **Sarhan, M., Layeghy, S., & Portmann, M. (2022).** *Evaluating Standard Feature Sets Towards Increased Generalisability and Explainability of ML-Based Network Intrusion Detection.* Big Data Research, 30, 100359. `arXiv:2104.07183`

### Contributors
* **Giovanni Del Bianco** — *MSc in Cybersecurity, University of Pisa* · [Portfolio](https://giovanni-del-bianco.github.io/) · [GitHub](https://github.com/Giovanni-Del-Bianco)
* **Federico Pucci** — *MSc in Cybersecurity, University of Pisa*

### License
This project is released under the **MIT License** — see the [`LICENSE`](LICENSE) file for details.