# BW-GLYCO: Physiology-First Causal State-Space Estimation, Interstitial Deconvolution, and Conformal Control Barrier Safety for Type 1 Diabetes

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Preprint](https://img.shields.io/badge/Preprint-PDF-b31b1b.svg)](paper/BW-GLYCO-T1D-Preprint.pdf)
[![Causality Audit](https://img.shields.io/badge/Causality_Leakage-0.000000000000-brightgreen.svg)](t1d-forecast/results/verification_report.json)
[![UVA/Padova Audit](https://img.shields.io/badge/UVA%2FPadova_Zero--Trust-6%2F6_PASS_(4%2C500_days)-brightgreen.svg)](t1d-unified/results/sha256_manifest.json)

**BW-GLYCO** is an open-source, physiology-first framework unifying **clinical CGM blood glucose forecasting** (`BW-GLYCO-SSM` / `PhysioKalman-SSM`) and **closed-loop automated insulin delivery** (`BW-GLYCO-Unified` "Digital Beta-Cell" & v1 `BW-GLYCO-MPC`) around strictly causal interstitial transport deconvolution, Bergman–Hovorka compartmental kinetics, online multi-timescale sensitivity adaptation, and conformal control barrier safety.

- **Preprint:** [BW-GLYCO-T1D-Preprint.pdf](paper/BW-GLYCO-T1D-Preprint.pdf) (LaTeX source in [paper/main.tex](paper/main.tex))
- **Author:** Theo Coleman (BespokeWorks AI, United Kingdom — `theo@bespokeworks.ai`)
- **License:** MIT License (full source code, zero-trust verifiers, verified numerical JSONs, and SHA-256 manifests)

> **Clinical & Regulatory Disclaimer:** This repository is for **scientific research and in-silico / retrospective benchmarking only**. It is **not** a medical device and has not been cleared by the FDA, MHRA, or EMA for clinical or patient use.

---

## Headline Results

### Part I — `BW-GLYCO-SSM`: Clinical CGM Forecasting

#### 1. GlucoFM-Bench (June 2026) — 30-Min Full-Shot OpenAccess (10 Valid Cohorts, 314 Subjects, 496,362 Windows)

`BW-GLYCO-SSM` sets a new OpenAccess state of the art of **13.96 mg/dL** 30-min RMSE and **92.85%** Surveillance Error Grid (SEG) No-Risk, winning **9/10** individual cohorts and outperforming every published time-series foundation model and deep sequence baseline.

| Cohort | Type | N | LSTM | Chronos-2 | TimesFM 2.5 | Timer | Moirai 2.0 | SSM (GPU, 482k) | Hybrid | **+Online RLS** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ShanghaiT1DM | T1D | 12 | 11.00 | 13.00 | 12.17 | 11.81 | 11.73 | 11.04 | 10.93 | **10.78** |
| HUPA-UCM | T1D | 25 | 16.71 | 18.35 | 17.87 | 17.89 | 18.12 | 16.20 | **16.12** | 16.14 |
| AZT1D | T1D | 25 | 19.43 | 20.47 | 21.30 | 21.54 | 22.71 | 19.17 | **19.04** | 19.09 |
| Bris-T1D Open | T1D | 20 | 17.83 | 19.05 | 19.53 | 19.45 | 20.32 | 17.53 | **17.44** | 17.50 |
| T1DM-UOM | T1D | 17 | 20.81 | 21.78 | 22.38 | 22.27 | 23.23 | 20.39 | **20.25** | 20.31 |
| D1NAMO | T1D | 7 | **18.65** | 20.73 | 19.82 | 19.36 | 18.86 | 19.04 | 18.86 | 18.87 |
| *6-T1D Mean* | *T1D* | *106* | *17.41* | *18.90* | *18.85* | *18.72* | *19.16* | *17.23* | ***17.11*** | *17.12* |
| ShanghaiT2DM | T2D | 99 | 10.57 | 11.80 | 11.25 | 11.29 | 11.16 | 10.42 | **10.28** | **10.28** |
| Hall2018 | Mix | 48 | 12.94 | 13.04 | 13.62 | 13.91 | 14.79 | **12.59** | 12.64 | **12.59** |
| BIG_IDEA_LAB | PreD | 16 | 14.65 | 14.65 | 15.26 | 15.51 | 15.50 | 14.13 | **14.10** | **14.10** |
| CGMacros | Mix | 45 | 16.37 | 16.16 | 16.99 | 17.45 | 17.96 | 15.61 | 15.52 | **15.51** |
| **Overall RMSE (mg/dL)** | **All** | **314** | 14.37 | 15.26 | 15.32 | 15.47 | 15.85 | 14.05 | **13.96** | **13.96** |
| **SEG No-Risk (%)** | **All** | **314** | 90.31% | 91.52% | 91.07% | 90.95% | 90.66% | 92.67% | 92.69% | **92.85%** |

**Multi-Horizon Accuracy & Conformal `PI80` Calibration (`BW-GLYCO-SSM + Online RLS`):**
- **15 min:** `7.17` RMSE / `4.80` MAE | `98.55%` CEG-A | `97.87%` SEG No-Risk | `80.1%` PI80 coverage
- **30 min:** `13.96` RMSE / `9.66` MAE | `92.59%` CEG-A | `92.85%` SEG No-Risk | `80.4%` PI80 coverage
- **60 min:** `23.13` RMSE / `16.63` MAE | `80.17%` CEG-A | `83.72%` SEG No-Risk | `81.0%` PI80 coverage
- **90 min:** `28.26` RMSE / `20.91` MAE | `72.40%` CEG-A | `78.22%` SEG No-Risk | `81.1%` PI80 coverage

#### 2. GlucoBench (ICLR 2025) — 10-Seed (`10..19`) 60-Min Trajectory Protocol

`BW-GLYCO-SSM` beats every published baseline on both large-cohort **Weinstock** (200 T1D subjects) and small-cohort **Dubosson / D1NAMO** (eliminating deep-model overfitting completely), with an automated end-to-end future-perturbation causality error of exactly **`0.000000000000`**.

| Model | Weinstock ID RMSE | Weinstock ID MAE | Weinstock OD RMSE | Weinstock OD MAE | Dubosson ID RMSE | Dubosson ID MAE | Dubosson OD RMSE | Dubosson OD MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Gluformer (pub.) | 14.07 | 12.09 | 15.94 | 13.65 | 21.74 | 19.40 | 23.48 | 20.70 |
| XGBoost (pub.) | 13.63 | 11.61 | 15.36 | 13.04 | 21.18 | 19.09 | 17.57 | 15.42 |
| Latent ODE (pub.) | 13.54 | 11.45 | 15.06 | 12.72 | 20.14 | 17.88 | 17.38 | 15.12 |
| N-HiTS (pub.) | 13.29 | 11.21 | 14.52 | 12.24 | 17.45 | 14.79 | 18.20 | 15.59 |
| Transformer (pub.) | 13.22 | 11.22 | 14.15 | 11.91 | 16.62 | 14.04 | 15.71 | 12.98 |
| Linear (pub.) | 13.60 | 11.46 | 15.58 | 13.09 | 12.07 | 9.97 | 15.69 | 11.90 |
| **BW-GLYCO-SSM (+RLS)** | **11.77** (*−11.0%*) | **9.82** (*−12.4%*) | **13.69** (*−3.3%*) | **11.46** (*−3.8%*) | **10.75** (*−10.9%*) | **8.77** (*−12.0%*) | **14.77** (*−5.9%*) | **11.49** (*−3.4%*) |

---

### Part II — `BW-GLYCO-Unified` ("Digital Beta-Cell"): FDA UVA/Padova `simglucose` Control

Evaluated behind a strict `ZeroOracleFirewall` across **12,600 total patient-days** on all 30 virtual patients (10 Adults, 10 Adolescents, 10 Children) of the FDA-accepted UVA/Padova T1D simulator, including **4,500 verified patient-days** for `BW-GLYCO-Unified` (**6/6** independent zero-trust checks PASS, **0.00%** catastrophic `<10 mg/dL` hypoglycemia across every episode).

#### 1. Fully Closed-Loop (Unannounced Meals / No-MA — 900 Patient-Days per Controller)

| Controller | Source / Protocol | Magni Med [IQR] (Mean) | TIR Med (Mean) | TITR | TBR `<70` | TBR `<54` | CV% | Fail `<10` (`<40`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PID` (pub.) | Fox MLHC 2020 | 8.86 [6.8–14.3] | 71.68% | — | (1.98% med) | — | — | 0.12% |
| `SAC-GRU` (pub. SOTA) | Fox MLHC 2020 | 6.50 [4.8–9.3] | **72.68%** | — | (0.73% med) | — | — | 0.07% |
| `TD3-BC` (pub. SOTA) | Emerson JBI 2023 | — | (65.3%) | — | 0.2% | — | 33.3% | 0.00% |
| `PID-NoMA` | Local 30p×3s×10d | 6.87 [4.26–11.26] (8.50) | 68.17% (68.30%) | 48.25% | 3.32% | 0.79% | 38.0% | 2.22% (7.78%) |
| `BW-GLYCO-MPC` (v1) | Local 30p×3s×10d | 5.23 [3.79–10.04] (7.00) | 69.19% (71.17%) | 47.43% | 1.59% | 0.32% | 34.0% | **0.00%** (6.67%) |
| **`BW-GLYCO-Unified`** | **Local 30p×3s×10d** | **5.02 [3.64–8.50] (6.69)** | **71.99% (72.58%)** | **49.32%** | **1.18%** | **0.22%** | **33.4%** | **0.00% (3.33%)** |

*Adults reach **85.82%** median TIR (**83.00%** mean) with **0.00%** `<40 mg/dL` failure; Children `<40 mg/dL` failure drops **4×** (`13.33% → 3.33%`).*

#### 2. Hybrid Closed-Loop (Meal Announcement / MA — 900 Patient-Days per Controller)

Zero-oracle `BW-GLYCO-Unified` surpasses even Fox et al.'s full 13D-state `RL-Oracle` on **both** primary clinical axes:

| Controller | Source / Protocol | Magni Med [IQR] (Mean) | TIR Med (Mean) | TBR `<70` | TBR `<54` | CV% | Fail `<10` (`<40`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `RL-MA*` (pub. SOTA) | Fox MLHC 2020 | 4.24 [3.0–6.5] | 77.12% | (0.00% med) | — | — | 0.00% |
| *`RL-Oracle`* *(13D true state)* | *Fox MLHC 2020* | *3.58 [1.9–5.4]* | *78.78%* | *(0.00% med)* | — | — | *0.01%* |
| `BB-MA` | Local 30p×3s×10d | 6.06 [3.42–12.65] (10.70) | 84.33% (81.17%) | 10.03% | 4.44% | 30.2% | 3.33% (25.56%) |
| `BW-GLYCO-MPC` (v1) | Local 30p×3s×10d | 3.78 [2.45–7.59] (5.54) | 84.00% (80.49%) | 1.96% | 0.40% | 28.4% | **0.00%** (10.00%) |
| **`BW-GLYCO-Unified`** | **Local 30p×3s×10d** | **3.53 [2.63–6.51] (5.20)** | **84.26% (80.20%)** | **1.27%** | **0.29%** | **28.1%** | **0.00% (7.78%)** |

#### 3. Emerson Clinical Robustness Stress Suite — 8/8 Sweep (3,600 Patient-Days)

`BW-GLYCO-Unified` sweeps **8/8** clinical perturbations over calibrated `PID-NoMA`/`BB-MA` with **0.00%** catastrophic `<10 mg/dL` failure on all 8 tests and **0.00%** severe `<40 mg/dL` failure on 5/8 tests (`-30%` SI shift, 30m CGM dropouts, `-30 mg/dL` compression lows, irregular meals + snacks, and 30m pump occlusion/delay). Under `+40%` carb overestimation (MA), `BW-GLYCO-Unified` achieves **3.78** median Magni Risk and **91.08%** median TIR (vs. `16.58` Magni / `46.67%` Fail40 for `BB-MA`).

---

## Repository Structure

```text
BW-GLYCO/
├── paper/
│   ├── BW-GLYCO-T1D-Preprint.pdf        # Compiled manuscript (0 Overfull hbox warnings)
│   ├── main.tex                         # Pure-ASCII LaTeX source
│   └── references.bib                   # Verified BibTeX references
├── t1d-forecast/                        # Part I: BW-GLYCO-SSM (GlucoFM-Bench & GlucoBench)
│   ├── verify_t1d_forecast.py           # Zero-trust verifier (0.000000000000 causality audit)
│   ├── src/
│   │   ├── physio_features.py           # CID-Bank deconvolution, Bergman-Hovorka ODE, MOB/IOB, RLS
│   │   ├── physio_kalman_ssm.py         # 482k-param DiffCID + dilated selective-gate SSM (PyTorch)
│   │   ├── train_glucofm_ssm_gpu.py     # GlucoFM-Bench GPU training, hybrid fusion & Online-RLS-TTA
│   │   ├── train_glucobench_ssm_gpu.py  # GlucoBench 10-seed GPU training & RLS pipeline
│   │   ├── exp_glucofm_physio.py        # Linear/GBDT physiological baselines on GlucoFM-Bench
│   │   ├── exp_glucobench_physio.py     # Linear/GBDT physiological baselines on GlucoBench
│   │   ├── benchmarks.py                # Exact GlucoFM-Bench & GlucoBench loaders + CEG/SEG metrics
│   │   ├── calibration_gate.py          # Baseline reproduction gate
│   │   └── build_summary.py             # Summary aggregator & SHA-256 manifest generator
│   ├── data/glucobench/                 # Official GlucoBench dataset YAML configs (no raw CSVs)
│   └── results/                         # Verified JSONs, verification_report.json, sha256_manifest.json
├── t1d-unified/                         # Part II (Flagship): BW-GLYCO-Unified Digital Beta-Cell
│   ├── run_unified_benchmarks.py        # Full 4,500 patient-day UVA/Padova benchmark runner
│   ├── verify_unified.py                # 6/6 independent zero-trust verifier
│   ├── dev_eval.py                      # Fast diagnostic evaluator
│   ├── src/
│   │   ├── cid_meal_observer.py         # Layer 1: Causal Savitzky-Golay CID + FPIR + Self-ID + Circadian
│   │   ├── conformal_mpc.py             # Layer 2: Numba JIT ACI Tube-ECBF + Conserved Super-Bolus NMPC
│   │   ├── controller.py                # Unified Digital Beta-Cell controller & U0..U4 ablation flags
│   │   ├── sim_harness.py               # ZeroOracleFirewall + unmodified UVA/Padova simglucose harness
│   │   └── metrics.py                   # Magni Risk, TIR/TITR/TBR/TAR, LBGI/HBGI, CV%, Fail10/Fail40
│   └── results/                         # All 16 verified JSONs + sha256_manifest.json
├── t1d-control/                         # Part II (v1 Baseline): BW-GLYCO-MPC + Calibrated PID/BB
│   ├── run_benchmarks.py                # Full v1 benchmark & stress runner
│   ├── verify_t1d_control.py            # 5/5 independent zero-trust verifier
│   ├── calibrate_baselines.py           # PID-NoMA / PID-MA / BB-MA baseline calibration
│   ├── src/                             # 7-state UKF-DO, Numba JIT dual-horizon NMPC + Tube-ECBF
│   └── results/                         # All 30 verified JSONs + sha256_manifest.json
├── requirements.txt
└── LICENSE
```

---

## Quickstart & Independent Zero-Trust Verification

### 1. Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run Part II (`BW-GLYCO-Unified`) Zero-Trust Verification (No External Data Needed)

`simglucose` installs the FDA-accepted 30-patient UVA/Padova virtual cohort directly via `pip`. You can immediately run the **6/6 independent zero-trust audit** (AST zero-oracle check, multi-day Day-1 & Day-3 counterfactual causality check, unmodified `T1DSimEnv` equivalence, deterministic 10-day No-MA/MA & 5-day stress replays, and SHA-256 verification):

```bash
cd t1d-unified
python verify_unified.py
```

To re-run the full **4,500 patient-day** `BW-GLYCO-Unified` benchmark suite (No-MA 900d + MA 900d + 5-tier ablation 1,500d + 8 Emerson stress tests 1,200d):

```bash
cd t1d-unified
python run_unified_benchmarks.py
```

To verify the v1 `BW-GLYCO-MPC` controller and calibrated `PID`/`BB` baselines (**5/5** checks):

```bash
cd t1d-control
python verify_t1d_control.py
```

### 3. Run Part I (`BW-GLYCO-SSM`) Forecasting & Causality Audit

Third-party clinical CGM datasets are not redistributed in this repository; download them directly from their official upstream hosts:
- **GlucoFM-Bench (June 2026):** Download `train.parquet` and `test.parquet` from [HuggingFace `glucofmbench/GlucoFM-Bench`](https://huggingface.co/datasets/glucofmbench/GlucoFM-Bench) into `t1d-forecast/data/glucofm/`.
- **GlucoBench (ICLR 2025):** Download `weinstock.csv` and `dubosson.csv` from [IrinaStatsLab/GlucoBench](https://github.com/IrinaStatsLab/GlucoBench) into `t1d-forecast/data/glucobench/raw_data/`.
- **Surveillance Error Grid (SEG) Risk Table:** Place the official Klonoff 600×600 SEG matrix at `t1d-forecast/data/seg_risk_table.npy`.

Then train and run the independent **4-part zero-trust verification & `0.000000000000` future-perturbation causality audit**:

```bash
cd t1d-forecast
python src/train_glucofm_ssm_gpu.py
python src/train_glucobench_ssm_gpu.py
python verify_t1d_forecast.py
```

---

## Citation

If you use `BW-GLYCO`, `BW-GLYCO-SSM`, or `BW-GLYCO-Unified` in your research, please cite:

```bibtex
@article{coleman2026bwglyco,
  title   = {{BW-GLYCO}: Physiology-First Causal State-Space Estimation, Interstitial Deconvolution, and Conformal Control Barrier Safety for Type 1 Diabetes},
  author  = {Coleman, Theo},
  year    = {2026},
  note    = {Preprint. Open-source MIT release at https://github.com/c1theo/BW-GLYCO}
}
```
