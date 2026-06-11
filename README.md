<div align="center">

# ⚡ Hybrid Neural-Classical Correction

### Hybrid Neural-Classical Correction for Frozen Time Series Foundation Models

**A Comprehensive Ablation Study on High-Frequency Stock Prediction**

[![Paper](https://img.shields.io/badge/Paper-IEEE-blue?style=for-the-badge&logo=ieee)](/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

<br/>

| Metric | TimesFM (Frozen) | **GatedLinear+RF (Ours)** | Improvement |
|:------:|:----------------:|:-------------------------:|:-----------:|
| Mean Per-Day Corr | 0.059 | **0.373** | **6.4×** |
| Pooled Corr | 0.061 | **0.597** | **9.8×** |
| RMSE (%) | 0.1946 | **0.1535** | **21.1%↓** |

</div>

---

## 📌 Overview

Foundation models like [TimesFM](https://arxiv.org/abs/2310.10688) (200M params) achieve impressive zero-shot generalization but produce **near-zero correlation** (0.059) on high-frequency stock returns. Rather than expensive fine-tuning, we keep TimesFM **completely frozen** and train lightweight correction modules on top.

Our key insight: **combining neural correction with classical Random Forest residual learning** dramatically outperforms either approach alone.

```
                    ┌─────────────────────┐
  Premarket Data    │   TimesFM (200M)    │──── Base Prediction ŷ_tfm
  (300 × 7)   ───► │      FROZEN         │
                    └─────────────────────┘
                              │
                              ▼
                    ┌─────────────────────┐
  Premarket Data    │  Neural Corrector   │──── Δy_neural
  + Multiscale  ───►│  (AttnCorrect or    │
  + ŷ_tfm          │   GatedLinear)      │
                    └─────────────────────┘
                              │
                         ŷ_tfm + Δy_neural
                              │
                              ▼
                    ┌─────────────────────┐
  Summary Features  │   Random Forest     │──── Δy_RF  (★ largest single
  + Residuals  ────►│   250 trees, d=12   │         component contribution)
                    └─────────────────────┘
                              │
                              ▼
                      Final Prediction ŷ
```

## 🏗️ Architecture

We compare two neural correction architectures, both augmented with Random Forest residual learning:

### AttnCorrect (~471K params)

Multi-head self-attention over premarket sequences for flexible temporal pattern learning.

```
Premarket (300×7) ─► Linear Embed (128) ─► [Transformer Block ×2] ─► Mean Pool
                                              │  4-head attention   │
                                              │  FFN 128→256→128    │     ──► Concat ─► Fusion MLP ─► Δy
                                              │  + Residual + LN    │              ▲          (384→256→128→60)
TimesFM ŷ (60) ──────► TFM Encoder (128) ─────────────────────────────────────────┤
Multiscale m (21) ───► MS Encoder (128)  ──────────────────────────────────────────┘
```

### GatedLinear (~49K params) — **9× fewer parameters, best overall performance**

Low-rank bilinear projection with learned gating for extreme parameter efficiency.

```
Premarket (300×7) ─► Bilinear: V'XV ─► Flatten (32) ─┐
                     (300×8)×(300×7)×(7×4) = 8×4      ├─► Concat (113) ─► MLP ─┬─► Gate g = σ(Wh)  ─┐
TimesFM ŷ (60) ───────────────────────────────────────┤                        │                     ├─► Δy = g ⊙ r
Multiscale m (21) ────────────────────────────────────┘                        └─► Residual r = Wr ──┘
```

## 📊 Results

### Aggregate Performance (10 Stocks, 12 Model Variants)

| Model | MAE(%) ↓ | RMSE(%) ↓ | Per-Day Corr ↑ | Cross-Day Corr ↑ | Pooled Corr ↑ |
|:------|:--------:|:---------:|:--------------:|:----------------:|:-------------:|
| **GatedLinear+RF** | **0.1079** | **0.1535** | **0.373** | 0.563 | **0.597** |
| AttnCorrect+RF | 0.1081 | 0.1547 | 0.368 | **0.582** | 0.589 |
| GatedLinear-NoBilinear | 0.1071 | 0.1600 | 0.342 | 0.506 | 0.504 |
| GatedLinear-NoGate | 0.1084 | 0.1666 | 0.286 | 0.362 | 0.432 |
| MLP | 0.1105 | 0.1679 | 0.241 | 0.496 | 0.458 |
| GatedLinear-NoRF | 0.1087 | 0.1710 | 0.215 | 0.306 | 0.322 |
| AttnCorrect-NoRF | 0.1091 | 0.1740 | 0.234 | 0.383 | 0.370 |
| LSTM | 0.1082 | 0.1744 | 0.352 | 0.463 | 0.494 |
| BiLSTM | 0.1090 | 0.1779 | 0.342 | 0.465 | 0.474 |
| AttnCorrect-NoAttn | 0.1109 | 0.1922 | 0.135 | 0.418 | 0.200 |
| TimesFM Base | 0.1113 | 0.1946 | 0.059 | −0.036 | 0.061 |
| HistMean | 0.1115 | 0.1946 | 0.044 | 0.000 | 0.061 |

### Per-Stock Improvement (GatedLinear+RF vs Frozen TimesFM)

| Stock | RMSE Reduction | Per-Day Corr: Before → After | Pooled Corr: Before → After |
|:-----:|:--------------:|:----------------------------:|:---------------------------:|
| NVDA  | 31.7% ↓ | 0.018 → **0.473** | 0.165 → **0.739** |
| MSFT  | 17.7% ↓ | 0.099 → **0.424** | 0.075 → **0.624** |
| AAPL  | 2.5% ↓  | 0.033 → **0.171** | 0.040 → **0.347** |
| GOOG  | 22.8% ↓ | 0.054 → **0.383** | −0.014 → **0.646** |
| GOOGL | 24.9% ↓ | 0.120 → **0.408** | 0.070 → **0.669** |
| AMZN  | 14.0% ↓ | 0.087 → **0.351** | 0.085 → **0.527** |
| META  | 16.7% ↓ | 0.083 → **0.399** | 0.158 → **0.659** |
| AVGO  | 27.1% ↓ | 0.010 → **0.395** | −0.075 → **0.685** |
| TSLA  | 23.1% ↓ | 0.109 → **0.458** | 0.136 → **0.644** |
| NFLX  | 8.2% ↓  | −0.027 → **0.268** | −0.025 → **0.434** |

## 🔬 Key Findings from Ablation

### Finding 1: Random Forest is the single most impactful component

| Component Removed | Δ Per-Day Corr | Δ Cross-Day Corr |
|:------------------|:--------------:|:----------------:|
| RF from GatedLinear | **+0.158** | **+0.257** |
| RF from AttnCorrect | **+0.134** | **+0.199** |
| Self-Attention | +0.099 | −0.035 |
| Gating Mechanism | −0.072 | −0.056 |
| Bilinear Projection | −0.128 | −0.200 |

> **Classical ML remains highly valuable even in the era of foundation models.** RF provides complementary capabilities that neural networks alone cannot match.

### Finding 2: Simpler architectures win without classical support

When RF is removed, the simpler NoBilinear variant (0.342 corr) **outperforms** full GatedLinear (0.215 corr). The bilinear projection's 65× compression loses fine-grained temporal info that RF normally compensates for.

### Finding 3: Self-attention provides the largest positive neural contribution

+0.099 per-day correlation — it enables flexible temporal pattern learning across the 300-bar premarket sequence.

### Finding 4: Parameter efficiency is achievable

GatedLinear+RF achieves **best overall performance** with **9× fewer neural parameters** than AttnCorrect+RF.

| Component | AttnCorrect | GatedLinear |
|:----------|:-----------:|:-----------:|
| Premarket processing | ~66,000 | 2,428 |
| Attention/Bilinear | ~200,000 | — |
| Encoder/Fusion MLP | ~190,000 | ~31,000 |
| Output layers | ~15,000 | ~15,000 |
| **Total** | **~471,000** | **~49,000** |

## 📁 Project Structure

```
tensorgate-fm/
├── tensorgate_ablation.py      # Main ablation study script (all 12 model variants)
├── data/
│   └── data.csv                # 1-min bar data: 2M+ rows, 10 tickers
├── results/
│   └── tensorgate_ABLATION_FAIR_results_*.txt
├── paper/
│   └── paper.tex               # LaTeX source
└── README.md
```

## 🚀 Quick Start

### Requirements

```bash
pip install torch numpy pandas scikit-learn google-cloud-aiplatform
```

TimesFM requires the [Google Cloud TimesFM package](https://github.com/google-research/timesfm):

```bash
pip install timesfm
```

### Run the Full Ablation

```bash
python tensorgate_ablation.py
```

This trains and evaluates all 12 model variants across 10 stocks:
- **5 baselines**: HistMean, MLP, LSTM, BiLSTM, TimesFM Base
- **2 full hybrid models**: AttnCorrect+RF, GatedLinear+RF
- **5 ablation variants**: NoRF, NoGate, NoBilinear, NoAttn

Results are saved to `tensorgate_ABLATION_FAIR_results_<timestamp>.txt`.

## 📐 Dataset

| Property | Value |
|:---------|:------|
| **Stocks** | NVDA, MSFT, AAPL, GOOG, GOOGL, AMZN, META, AVGO, TSLA, NFLX |
| **Total Rows** | 2,011,399 |
| **Timeframe** | Dec 2024 – Jan 2026 |
| **Granularity** | 1-minute bars |
| **Features** | Normalized OHLC, log-volume, momentum, intra-bar volatility |
| **Input Window** | Premarket 4:30–9:29 AM (300 bars × 7 features) |
| **Prediction Horizon** | Opening hour 9:30–10:30 AM (60 bars) |
| **Split** | 186 train / 40 val / 40 test days (chronological, no shuffle) |

You can download the dataset from releases page

### Data Leakage Prevention

1. **Strict temporal separation** — inputs use only pre-9:30 AM data; targets are 9:30–10:30 AM only
2. **Chronological splits** — no shuffling; test days strictly follow training
3. **Training-only normalization** — volatility stats computed on train set only
4. **Frozen foundation model** — TimesFM weights never updated

## 📖 Citation

```bibtex
@inproceedings{dewage2026tensorgate,
  title     = {Hybrid Neural-Classical Correction for Frozen Time Series Foundation Models: 
               A Comprehensive Ablation Study on High-Frequency Stock Prediction},
  author    = {Dewage, Kasun and De Silva, Suranadi and Mondal, Shankhadeep},
  booktitle = {Proceedings of the International Joint Conference on Neural Networks (IJCNN)},
  year      = {2026},
  address   = {Maastricht, The Netherlands},
  publisher = {IEEE},
  note      = {To appear}
}
```

## 📬 Contact

| Author | Affiliation | Email |
|:-------|:------------|:------|
| Kasun Dewage | Dept. of Mathematics, UCF | KasunTharuka.Dewage@ucf.edu |
| Suranadi De Silva | Dept. of Computer Science, UCF | su966204@ucf.edu |
| Shankhadeep Mondal | Dept. of Mathematics, UCF | shankhadeep.mondal@ucf.edu |

## 📄 License

This project is released under the [MIT License](LICENSE).
