# Shield-Jev (Clean Release)

Self-contained, clean implementation of the **Shield-Jev-1.0** data pipeline (`jev_pipeline`) and **Calibrated Multi-Task Decision Adaptation (CMDA)** training/evaluation codebase, aligned with the technical report and the two release checkpoints:

- **Shield-Jev-1.0-9B** (`arm23_FinalChampionB_arm13_statsMC_loraP10_r32_l20x16/checkpoints/step-004000`, initialized from `elephant-1`)
- **Shield-Jev-1.0-27B** (`arm26_RiskJEV27B_Final_ppu16/checkpoints/step-004000`, initialized from `mammoth-1`)

All non-paper experimental branches (`v1`–`v7` legacy methods, multimodal vision, 0.8B Decision Index, built-in abstention token / BAT, SpectrumMC MLP, and checkpoint soup) are removed.

---

## Paper-to-Code Mapping

| Paper Section / Equation | Method Component | Implementation |
| :--- | :--- | :--- |
| **Sec. 3.1–3.3** | Five-field decision schema (`state`, `question`, `options`, `target`, `metadata`) across Choice, Noul, Score, Multi-Choice, and Abstention | `core/records.py`, `core/decision_protocol.py`, `training/methods/riskjev/prompt.py` |
| **Sec. 3.4** | Rule-based cleaning, deduplication, leak guard, offline base-model NLL scoring, and data augmentation | `jev_pipeline/stages/quality/`, `training/data/difficulty/`, `jev_pipeline/stages/augmentation/` |
| **Sec. 4.1** | Single-pass Qwen3.5 hybrid backbone (`slot_lm` + `block_bidirectional`), frozen `slot_weight`, rank-32 LoRA, Block-0 prefix cache | `training/methods/riskjev/model.py`, `training/methods/riskjev/prompt.py` |
| **Sec. 4.2, Eq. (1)** | Proper scoring categorical loss $\mathcal{L}_{\mathrm{cat}}$ (CE + Brier) and C1-smooth GRC outlier tail damping ($\tau = 5.0$ at 9B) | `training/methods/riskjev/tricks/ce_brier.py`, `training/methods/riskjev/tricks/component_loss_control.py` |
| **Sec. 4.2, Eqs. (2)–(3)** | Five-scalar monotonic multi-select readout $(b_{\mathrm{mc}}, \eta_{\mathrm{mc}}, u_1, u_2, u_3)$ and asymmetric BCE + Brier + margin loss $\mathcal{L}_{\mathrm{multi}}$ | `training/methods/riskjev/tricks/mc_readout.py` |
| **Sec. 4.2, Eq. (4)** | Matched-pair counterfactual abstention loss $\mathcal{L}_{\mathrm{abst}}$ with offline $g \in \{0, 1\}$, hinges, and `paired-length-balanced` batching | `training/methods/riskjev/tricks/paired_refusal.py`, `training/runtime/ddp_batches.py` |
| **Sec. 4.2 & App. B** | Five-stream 512k schedule, $\mathcal{D}_{\mathrm{gold}}$ vs $\mathcal{D}_{\mathrm{replay}}$ dual routing, and frozen-reference forward KL $\mathcal{L}_{\mathrm{kl}}$ ($T = 2.0$) | `jev_pipeline/stages/mixture/riskjev_slotted_mixer.py`, `training/methods/riskjev/tricks/selective_kl.py`, `training/methods/riskjev/tricks/general_specialist.py` |
| **App. B, Table 3** | Shield-Jev-1.0-9B (`arm23`) and Shield-Jev-1.0-27B (`arm26`) exact recipes | `configs/shield_jev_9b_arm23.json`, `configs/shield_jev_27b_arm26.json`, `configs/pipeline_512k_9b.json`, `configs/pipeline_512k_27b.json` |
| **Sec. 5 & App. C** | Unified GRC, General, Multi-Select, and Abstention evaluation (`ALL_GRC`, `ALL_FINANCE`, `ALL_LAW`, bench-equal-weight metrics) | `evaluators/benchmark.py`, `evaluators/unified_runtime.py`, `metrics/calibration.py`, `metrics/multilabel.py` |

---

## Directory Layout

```text
risk_jev/
├── configs/                        # Exact 9B (arm23), 27B (arm26), and official evaluation YAML/JSON configs
├── core/                           # Five-field record schema, prompt protocol, prefix cache
├── deployment/                     # Model staging, multi-GPU admission, topology, and four-goal report summary
├── evaluators/                     # Unified benchmark runner and bench-level metrics
├── jev_pipeline/                   # Pluggable 6-stage data, mixture, augmentation, training & eval CLI
├── metrics/                        # Accuracy, ECE, Brier, NLL, multilabel Exact/F1, aggregation
├── rewards/                        # Shared CE + Brier scoring helpers
├── tools/                          # Decision-Index kit, sharded runners, and insufficient-evidence evaluation
├── training/
│   ├── data/                       # Indexed rows, abstention schema, difficulty NLL, mixture helpers
│   ├── methods/riskjev/            # Clean CMDA model, method, prompt, distillation, kernels, 8 tricks
│   ├── runtime/                    # DDP training loop, paired-length-balanced batching, FLA kernels
│   └── trainers/riskjev/train.py   # Training entry point
├── CONTRIBUTORS.md                 # Full team contributor credits
└── tests/                          # Unit tests for CMDA losses, configs, and pipeline validation
```

---

## Quickstart

### 1. Inspect registered CMDA tricks and pipeline plugins

```bash
PYTHONPATH=. python3 -m training.trainers.riskjev.train --list-tricks
PYTHONPATH=. python3 -m jev_pipeline list-plugins
```

### 2. Validate 9B (`arm23`) and 27B (`arm26`) configs

```bash
# Flat trainer recipes
PYTHONPATH=. python3 -m training.trainers.riskjev.train --config configs/shield_jev_9b_arm23.json --print-config
PYTHONPATH=. python3 -m training.trainers.riskjev.train --config configs/shield_jev_27b_arm26.json --print-config

# Declarative jev_pipeline configs
PYTHONPATH=. python3 -m jev_pipeline validate --config configs/pipeline_512k_9b.json
PYTHONPATH=. python3 -m jev_pipeline validate --config configs/pipeline_512k_27b.json
```

### 3. Launch DDP training (16 GPUs, global batch 128 = 16 × 2 × 4, 4,000 steps)

```bash
# Shield-Jev-1.0-9B (arm23)
PYTHONPATH=. torchrun --standalone --nproc_per_node=16 \
  -m training.trainers.riskjev.train \
  --config configs/shield_jev_9b_arm23.json

# Shield-Jev-1.0-27B (arm26)
PYTHONPATH=. torchrun --standalone --nproc_per_node=16 \
  -m training.trainers.riskjev.train \
  --config configs/shield_jev_27b_arm26.json
```

### 4. Run evaluation

```bash
PYTHONPATH=. python3 -m evaluators.benchmark --config <eval_config.yaml>
```

### 5. Run unit tests

```bash
PYTHONPATH=. pytest -q tests/
```

---

## Official Evaluation Datasets (`benchmark/risk_jev`)

All official RiskJEV / Shield-Jev 1.0 evaluation datasets (`GRC-Decision-Index`, `Multi-Select 13,379`, `Absent-Option & Insufficient-Evidence 1,200-Pair Abstention`, `12-Benchmark General Suite`, and `Public Jev Decision Index v0.3`) are hosted in the companion benchmark repository:

- **Benchmark Repository**: `https://code.alipay.com/international_risk_intelligence/benchmark` (`benchmark/risk_jev/`)
- **Core & Multi-Select & Abstention Evaluation**: `PYTHONPATH=. python3 -m evaluators.benchmark --config configs/eval_core.yaml`
- **Full GRC-Decision-Index Evaluation**: `PYTHONPATH=. python3 -m evaluators.benchmark --config configs/eval_grc.yaml`
- **Unified Four-Goal Report Aggregation**: `PYTHONPATH=. python3 deployment/summarize_phase1.py --core-dir ./outputs/eval_core --grc-dir ./outputs/eval_grc --model shield-jev-1.0-9b --out ./outputs/phase1_report.json`

---

## Contributors

We gratefully acknowledge all team members who contributed to **RiskJEV (Shield-Jev 1.0)**.

## Equal-Contribution Core Authors

- **Kangzhi Zhang**
- **Suyang Zhong** (钟点, `suyang.zsy@ant-intl.com`)
- **Jingzhe Zhu** (原神, `zhujingzhe.zjz@ant-intl.com`)

## Core Contributors

- **Liyao Sun**
- **Daoyuan Lin**
- **Jing Wang**
- **Zilin Wang**
- **Zeqi Ren**
- **Tian Gan**
- **Zeyin Tao** (昼灯, `taozeyin.tzy@ant-intl.com`)
- **Zhongqi Chen** (`chenzhongqi.czq@antgroup.com`)

## Corresponding Authors & Project Leads

- **Hui Wei**
- **Qingqing Sun**
- **Shuai Chen**
- **Tianyi Zhang**
