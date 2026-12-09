<div align="center">
  <img src="assets/ant_international_logo.png" alt="Ant International" height="46"/>

  <h1>Shield-Jev 1.0: A Calibrated Enterprise Risk Decision Model</h1>

  <p>
    <b>面向企业级治理、风险与合规（GRC）的统一单次前向校准决策大模型</b><br/>
    <i>Unified Single-Pass Decision Models Across 12 Enterprise GRC Domains — Native Calibration, Single-Pass Multi-Select &amp; Faithful Abstention</i>
  </p>

  <p>
    <a href="#-key-results-at-a-glance"><b>Key Highlights</b></a> ·
    <a href="#-grc-decision-index-leaderboard"><b>GRC Leaderboard</b></a> ·
    <a href="#-multi-select--counterfactual-abstention"><b>Multi-Select &amp; Abstention</b></a> ·
    <a href="#-production-serving-efficiency"><b>Serving Efficiency</b></a> ·
    <a href="#-cmda-architecture--data-paradigm"><b>CMDA Framework</b></a> ·
    <a href="https://code.alipay.com/international_risk_intelligence/benchmark/tree/master/benchmark/shield_jev"><b>Benchmark Suite</b></a>
  </p>
</div>

---

<div align="center">
  <img src="assets/overview_paradigm.png" alt="Shield-Jev 1.0 Paradigm Overview" width="100%"/>
</div>

> **Executive Summary** — Enterprise governance, risk management, and compliance (GRC) demands fast, calibrated, evidence-grounded decisions across diverse regulatory domains, multi-obligation checklists, and incomplete filings. **Shield-Jev 1.0** (`9B` & `27B`), trained via **Calibrated Multi-Task Decision Adaptation (CMDA)** on the 12-domain **Shield-Jev-Data** corpus (`3.04M` GRC decisions), unifies **native `T = 1.0` probability calibration**, **single-pass multi-select scoring**, and **counterfactual abstention** inside a single model per scale—without sacrificing general decision capability.

---

## 🏆 Key Results at a Glance

- **Cross-Scale State-of-the-Art on GRC-Decision-Index (`692,656` decisions, `78` benchmarks, `12` domains)**
  - **Shield-Jev-1.0-9B** reaches **`82.15%` macro accuracy** (`+5.31` pp over `elephant-1`) and **`0.0652` ECE** (`-36.4%` calibration error), **surpassing every evaluated 9B and 27B open baseline** (including 27B `StartLux` at `79.27%` and `mammoth-1` at `78.76%`) with one-third the parameters.
  - **Shield-Jev-1.0-27B** advances further to **`84.26%` macro accuracy** (`+5.50` pp over `mammoth-1`) and **`0.0598` ECE** (`-36.4%`), ranking **#1 across all three GRC pillars** (*Governance* `83.44%`, *Risk Management* `86.09%`, *Compliance* `83.46%`).
- **Single-Pass Multi-Select Checklists (`5.84×` Fewer Forward Passes)**
  - Across `13,379` multi-obligation checklists (`78,190` candidate options), CMDA's 5-scalar monotonic readout eliminates raw-logit positive collapse (`6.39%` → **`45.50%` / `54.73%` Exact-Set Acc** and **`83.21%` / `86.25%` Micro-F1** in **one forward pass**), rising to **`47.68%` (9B) / `57.91%` (27B)** under per-option scoring.
- **Faithful Abstention Under Both Missing Options and Missing Evidence**
  - On `1,200` Equal-*K* **Absent-Option** pairs, paired success climbs to **`61.58%` (`+20.41` pp, 9B)** and **`87.67%` (`+17.84` pp, 27B)** while cutting forced guessing by more than half (`29.75% → 13.50%` at 9B; `26.17% → 8.67%` at 27B).
  - Zero-shot transfer to `1,200` **Insufficient-Evidence** pairs lifts 9B paired success by **`+37.42` pp to `75.00%`** (exceeding 27B `mammoth-1`) and 27B to **`72.42%` (`93.82%` on risk rules, `0.0323` ECE)**.
- **135k Long-Context Single-GPU Serving & General Capability Retention**
  - Scores **135k-token filings without truncation on a single 48 GB L20 GPU** (`20.7 GiB` peak memory, `2,866 tok/s`), delivers **`277 ms` P50 latency** (`29.2×` faster than CoT judging, **`0.0%` parse failures**), and accelerates 20-check contract reviews by **`18.4×` (`78–82 ms` warm latency)**—while keeping general accuracy and Public Skill within **`0.15` points** of the base model across `48,376` internal items and the 37-benchmark **Public Jev Decision Index v0.3**.

---

## 📊 GRC-Decision-Index Leaderboard

All models are evaluated from a **single checkpoint per scale** at temperature `T = 1.0` without post-hoc temperature scaling or input truncation across **12 GRC domains** grouped into **Governance** (`AI GOV`, `ESG`, `GOV`, `ASSU`), **Risk Management** (`TP`, `OPER`, `CYBER`, `FINR`), and **Compliance** (`PRIV`, `CONT`, `FCR`, `REG`).

### Pillar & Overall Comparison (9B & 27B Scales)

| Scale | Model | Overall Acc ↑ | Overall ECE ↓ | Governance Acc / ECE | Risk Mgmt Acc / ECE | Compliance Acc / ECE |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **9B** | Qwen3.5-9B | 67.91 | 0.1274 | 70.49 / 0.1222 | 70.69 / 0.1244 | 60.69 / 0.1387 |
| **9B** | Open-Jev-9B | 68.89 | 0.1574 | 69.69 / 0.1588 | 73.08 / 0.1516 | 62.84 / 0.1621 |
| **9B** | Kev-9B | 67.97 | 0.1620 | 70.18 / 0.1854 | 68.43 / 0.1214 | 63.97 / 0.1716 |
| **9B** | Clef-Flash | 70.15 | 0.1460 | 69.99 / 0.1547 | 76.02 / 0.1231 | 63.68 / 0.1587 |
| **9B** | OneJev1.6-9B | 73.07 | 0.1045 | 72.75 / 0.1124 | 76.36 / 0.0803 | 69.81 / 0.1200 |
| **9B** | KnowLine-9B | 74.51 | 0.1148 | 74.84 / 0.1124 | 77.96 / 0.1041 | 70.04 / 0.1309 |
| **9B** | d3-flash | 75.79 | 0.1036 | 77.35 / 0.1040 | 78.02 / 0.0960 | 70.77 / 0.1118 |
| **9B** | StartLux-9B | 76.31 | 0.0971 | 76.15 / 0.0937 | 80.23 / 0.0871 | 72.07 / 0.1141 |
| **9B** | elephant-1 | 76.84 | 0.1025 | 76.65 / 0.1095 | 78.05 / 0.0941 | 75.78 / 0.1012 |
| **9B** | **Shield-Jev-1.0-9B (Ours)** | **82.15** | **0.0652** | **82.45 / 0.0716** | **83.30 / 0.0602** | **80.37 / 0.0611** |
| **27B** | Qwen3.8-27B | 70.42 | 0.1614 | 69.03 / 0.1957 | 75.04 / 0.1247 | 67.32 / 0.1494 |
| **27B** | Qwen3.5-27B | 72.72 | 0.1359 | 73.08 / 0.1719 | 74.95 / 0.0948 | 69.58 / 0.1262 |
| **27B** | Open-Jev-27B | 72.73 | 0.2346 | 71.67 / 0.2127 | 79.56 / 0.2580 | 66.58 / 0.2421 |
| **27B** | Clef-27B | 72.60 | 0.1364 | 71.86 / 0.1490 | 75.34 / 0.1260 | 70.61 / 0.1284 |
| **27B** | OneJev1.6-27B | 76.50 | 0.1007 | 77.32 / 0.1028 | 79.56 / 0.0833 | 71.71 / 0.1172 |
| **27B** | Kev-27B | 77.03 | 0.1135 | 76.62 / 0.1310 | 81.24 / 0.0954 | 72.85 / 0.1065 |
| **27B** | mammoth-1 | 78.76 | 0.0940 | 78.37 / 0.1061 | 78.83 / 0.0808 | 79.29 / 0.0897 |
| **27B** | d3 | 79.20 | 0.0927 | 80.30 / 0.0937 | 81.85 / 0.0724 | 74.45 / 0.1142 |
| **27B** | StartLux-27B | 79.27 | 0.0889 | 79.94 / 0.0857 | 82.51 / 0.0696 | 74.52 / 0.1157 |
| **27B** | **Shield-Jev-1.0-27B (Ours)** | **84.26** | **0.0598** | **83.44 / 0.0691** | **86.09 / 0.0474** | **83.46 / 0.0591** |

### Fine-Grained 12-Domain Breakdown (`Shield-Jev 1.0` vs. Base Frontier Models)

| Model | AI GOV | ESG | GOV | ASSU | TP | OPER | CYBER | FINR | PRIV | CONT | FCR | REG |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| elephant-1 (9B) | 85.99 | 68.40 | 75.11 | 73.40 | 75.88 | 77.59 | 78.68 | 78.16 | 67.36 | 75.25 | 83.54 | **77.86** |
| **Shield-Jev-1.0-9B** | **89.60** | **74.04** | **85.81** | **82.17** | **86.01** | **89.36** | **79.44** | **83.57** | **84.79** | **80.25** | **84.56** | 77.83 |
| mammoth-1 (27B) | 86.20 | 70.79 | 80.14 | 72.28 | 80.69 | 80.97 | 82.14 | 76.05 | 70.24 | 78.58 | **84.74** | 82.18 |
| **Shield-Jev-1.0-27B** | **90.80** | **75.00** | **86.13** | **83.69** | **88.78** | **90.15** | **82.56** | **86.70** | **86.79** | **82.99** | 83.81 | **82.30** |

<div align="center">
  <img src="assets/results_analysis.png" alt="Shield-Jev-1.0-9B Comprehensive Results Analysis" width="100%"/>
</div>

---

## 🎯 Multi-Select & Counterfactual Abstention

### 1. Multi-Select Checklists (`13,379` Questions · `78,190` Candidate Options)

Applying a raw sigmoid to shift-invariant single-pass softmax logits collapses exact-set accuracy to `6.39%` (`100%` FPR). CMDA decouples ranking from thresholding with just **five learned readout scalars**, enabling calibrated **1× single-pass checklist scoring** (`5.84×` fewer forward passes) while also improving per-option (`Noul`) accuracy:

| 9B Model (Mode) | Exact Acc ↑ | Micro-F1 ↑ | Miss ↓ | FPR ↓ | 27B Model (Mode) | Exact Acc ↑ | Micro-F1 ↑ | Miss ↓ | FPR ↓ |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| elephant-1 (`1×` raw) | 6.39 | 61.94 | 0.00 | 100.0 | mammoth-1 (`1×` raw) | 6.39 | 61.94 | 0.00 | 100.0 |
| StartLux-9B (`Noul`) | 42.77 | 81.59 | 21.08 | 11.83 | d3 (`Noul`) | 51.15 | 84.76 | 17.09 | 10.36 |
| elephant-1 (`Noul`) | 45.56 | 82.85 | 18.66 | 12.21 | StartLux-27B (`Noul`) | 53.20 | 85.95 | 16.36 | 8.94 |
| **Shield-Jev-1.0-9B (`1×`)** | **45.50** | **83.21** | **16.92** | 13.52 | mammoth-1 (`Noul`) | 56.47 | 86.96 | 15.39 | 8.13 |
| **Shield-Jev-1.0-9B (`Noul`)** | **47.68** | **83.98** | **16.44** | 12.57 | **Shield-Jev-1.0-27B (`1×`)** | **54.73** | **86.25** | **14.14** | 10.77 |
| | | | | | **Shield-Jev-1.0-27B (`Noul`)** | **57.91** | **87.68** | **14.15** | **8.12** |

### 2. Counterfactual Paired Abstention (`1,200` Absent-Option Pairs & `1,200` Insufficient-Evidence Pairs)

Credit on **Paired Success (`Pair. ↑`)** requires answering the sufficient/answer-present view accurately *and* abstaining (`⊥`) when the ground-truth option is replaced or decisive evidence is redacted:

| Model | Absent-Option Pair. ↑ | Seen / Rule / OOD ↑ | Forced Guess ↓ | Insuff.-Evidence Pair. ↑ | Insuff. ECE ↓ | GRC / Rule / Extr. ↑ | Insuff. Forced ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3.5-9B | 3.75 | 6.57 / 1.83 / 1.77 | 65.17 | 6.33 | 0.0769 | 4.67 / 0.18 / 27.00 | 70.00 |
| StartLux-9B | 14.25 | 28.13 / 3.83 / 9.73 | 84.58 | 45.33 | 0.0412 | 32.00 / 49.27 / 64.50 | 10.50 |
| d3-flash (9B) | 43.33 | 53.80 / 35.33 / **40.71** | 45.58 | 32.00 | 0.0872 | 43.78 / 11.09 / 63.00 | 49.58 |
| elephant-1 (9B) | 41.17 | 55.85 / 35.17 / 9.73 | 29.75 | 37.58 | 0.0547 | 34.00 / 30.73 / 64.50 | 21.42 |
| **Shield-Jev-1.0-9B** | **61.58** | **89.73 / 44.50** / 30.97 | **13.50** | **75.00** | **0.0341** | **67.33 / 78.55 / 82.50** | **10.08** |
| mammoth-1 (27B) | 69.83 | 73.72 / 75.33 / 23.89 | 26.17 | 59.17 | 0.0424 | 52.22 / 77.27 / 25.00 | 22.50 |
| **Shield-Jev-1.0-27B** | **87.67** | **93.43 / 91.33 / 43.36** | **8.67** | **72.42** | **0.0323** | **64.22 / 93.82 / 32.00** | **17.17** |

### 3. General-Domain Retention (`48,376`-Item Internal Suite & `37`-Benchmark Public Jev Decision Index v0.3)

| Model | Internal Gen. Acc ↑ | Internal ECE ↓ | RAGTruth Recall ↑ | Public Skill (37-Bench) ↑ | Public Raw Acc ↑ | Public Breadth ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| elephant-1 (9B) | 80.89 | 0.0112 | 79.53 | 72.24 | 78.88 | 71.68 |
| **Shield-Jev-1.0-9B** | **80.74** | **0.0108** | **84.20** | **72.14** | **78.82** | **71.57** |
| mammoth-1 (27B) | 84.89 | 0.0132 | 82.71 | 75.34 | 81.19 | 75.00 |
| **Shield-Jev-1.0-27B** | **84.80** | **0.0139** | **84.52** | **75.19** | **81.10** | **74.85** |

---

## ⚡ Production Serving Efficiency

Evaluated on **NVIDIA L20 (48 GB, BF16)** across single-item GRC inference (`BS=1`), 135k-token regulatory filings, and 20-check contract audits with Gated DeltaNet recurrent prefix caching (`~32 KiB/token`, `100%` decision parity):

| Serving Mode / Benchmark | Hardware | Peak Memory | Median Latency (P50) | Throughput / Speed | Parse Failure |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Qwen3.5-9B (CoT Judge, 256 tok) | 1 × L20 | 19.4 GiB | 8,092 ms | 0.12 dec/s/GPU | 91.7% |
| Qwen3.5-9B (Direct JSON, 24 tok) | 1 × L20 | 19.4 GiB | 541 ms | 1.06 dec/s/GPU | 28.3% |
| mammoth-1 (27B, single-pass) | 2 × L20 | 56.0 GiB | 2,535 ms | 0.12 dec/s/GPU | 0.0% |
| d3 (27B, single-pass) | 2 × L20 | 51.5 GiB | 2,569 ms | 0.10 dec/s/GPU | 0.0% |
| **Shield-Jev-1.0-9B (Single-Pass, BS=1)** | **1 × L20** | **18.1 GiB** | **277 ms (`29.2×` faster)** | **1.05 dec/s/GPU** | **0.0%** |
| **Shield-Jev-1.0-9B (135k-Token Filing, Merged)** | **1 × L20** | **20.7 GiB** *(Dense: OOM)* | — | **2,866 tok/s** | **0.0%** |
| **Shield-Jev-1.0-9B (56k Prefix, 20-Check Warm)** | **1 × L20** | **1.76 GiB cache** | **82 ms** *(vs. 18.54 s uncached)* | **18.4× 20-check speedup** | **0.0%** |

---

## 🧠 CMDA Architecture & Data Paradigm

<div align="center">
  <img src="assets/cmda_framework.png" alt="Shield-Jev 1.0 Single-Pass Architecture and CMDA Workflow" width="100%"/>
</div>

**Calibrated Multi-Task Decision Adaptation (CMDA)** freezes the hybrid `Qwen3.5` backbone (`Gated DeltaNet` linear-memory document encoding + two-block bidirectional candidate attention) and trains lightweight **rank-32 LoRA adapters** plus **five scalar multi-select readout parameters** across five balanced streams (`512k` total examples, `4,000` steps at global batch size `128`):

1. **Proper-Scoring Categorical Calibration (`L_cat`)**: Couples cross-entropy with bounded Brier regularization (`λ = 1.0` at 9B, `0.75` at 27B) and C1-smooth outlier damping so raw `T = 1.0` softmax probabilities remain calibrated across 40×-imbalanced risk domains without post-hoc temperature tuning.
2. **Threshold-Decoupled Multi-Select Readout (`L_multi`)**: Maps candidate logits `z_1..K` to calibrated inclusion probabilities via five learned scalars `(b_mc, η_mc, u_1, u_2, u_3)` over summary statistics `(mean(z), logsumexp(z), log K)`—strictly order-preserving, checklist-length adaptive, and capable of predicting `∅`.
3. **Co-Located Counterfactual Abstention (`L_abst`)**: Co-locates answer-present and answer-missing views in length-balanced mini-batches with symmetric cross-view margin hinges and false-refusal protection (`β = 0.25`), transferring zero-shot to missing-evidence redactions.
4. **Dual General Retention (`D_gold` + `D_replay`)**: Combines `134k` difficulty-stratified verified general decisions with `228k` spherical-clustered replay examples anchored by selective forward KL (`T = 2.0`) to eliminate catastrophic forgetting.

<div align="center">
  <img src="assets/domain_distribution.png" alt="Shield-Jev-Data 12-Domain and ISO 31000 Stage Distribution" width="100%"/>
</div>

---

## 🔗 Companion Benchmark & Minimal Reproduction

All five official evaluation suites (**`GRC-Decision-Index`**, **`Multi-Select 13,379`**, **`Absent-Option & Insufficient-Evidence 1,200-Pair Abstention`**, **`12-Benchmark General Suite`**, and **`Public Jev Decision Index v0.3`**, totaling **`1.05M+` evaluation items**) are hosted in the companion benchmark repository:

- **Official Benchmark Suite**: [`international_risk_intelligence/benchmark` → `benchmark/shield_jev/`](https://code.alipay.com/international_risk_intelligence/benchmark/tree/master/benchmark/shield_jev)

<details>
<summary><b>Click to expand: Training, Evaluation &amp; Test Commands</b></summary>

<br/>

```bash
# 1. Validate exact 9B (arm23) and 27B (arm26) CMDA recipes & run unit tests
PYTHONPATH=. python3 -m jev_pipeline validate --config configs/pipeline_512k_9b.json
PYTHONPATH=. python3 -m jev_pipeline validate --config configs/pipeline_512k_27b.json
PYTHONPATH=.:tools/decision_index_kit pytest -q tests/ tools/decision_index_kit/tests/

# 2. Launch 16-GPU CMDA training (global batch 128 = 16 × 2 × 4, 4,000 steps)
PYTHONPATH=. torchrun --standalone --nproc_per_node=16 \
  -m training.trainers.shield_jev.train --config configs/shield_jev_9b_arm23.json

# 3. Evaluate single checkpoint across all official suites (assuming ../benchmark sibling checkout)
PYTHONPATH=. python3 -m evaluators.benchmark --config configs/eval_core.yaml
PYTHONPATH=. python3 -m evaluators.benchmark --config configs/eval_grc.yaml
PYTHONPATH=. python3 -m evaluators.benchmark --config configs/eval_grc_external.yaml
```

**Repository Structure**: `configs/` (exact 9B/27B training & eval configs) · `core/` (five-field decision schema & prefix cache) · `training/` (CMDA model, readout, losses & DDP runtime) · `jev_pipeline/` (6-stage data & mixture pipeline) · `evaluators/` & `metrics/` (unified benchmark runner & calibration metrics) · `deployment/` & `tools/` (long-context staging & Decision-Index toolkit).

</details>

---

## 👥 Team

- **Authors**: Kangzhi Zhang\*, Suyang Zhong\*, Jingzhe Zhu\*, Liyao Sun, Daoyuan Lin, Jing Wang, Zilin Wang, Zeqi Ren, Tian Gan, Hui Wei, Qingqing Sun, Shuai Chen, Tianyi Zhang *(\*Equal contribution)*
- **构建者**: 原神、钟点、点钰
