# TensorGate-FM

Code for the paper: *[Your Paper Title Here]*

## Overview

TensorGate-FM is a hybrid framework for intraday stock return prediction that combines Google's TimesFM foundation model with gated bilinear correction and random forest residual learning. This repository includes all baseline models, full models, and ablation variants (12 models total).

## Setup

```bash
pip install -r requirements.txt
```

## Data

Place your `data.csv` file in the project root. The CSV should contain 1-minute bar data with columns: `timestamp`, `ticker`, `Open`, `High`, `Low`, `Close`, `Volume`.

> **Note:** Raw data is not included in this repository due to licensing.

## Usage

```bash
python src/tensorgate_ablation.py
```

Results will be saved to a timestamped `.txt` file.

## Models

| # | Model | Description |
|---|-------|-------------|
| 1 | HistMean | Historical mean baseline |
| 2 | MLP | Multi-layer perceptron on flattened features |
| 3 | LSTM | Dual-branch LSTM (premarket + context) |
| 4 | BiLSTM | Bidirectional variant of Model 3 |
| 5 | TimesFM Base | Google TimesFM foundation model |
| 6 | AttnCorrect+RF | TimesFM + attention corrector + random forest |
| 7 | GatedLinear+RF | TimesFM + Tucker decomposition + gated MLP + RF |
| 8–12 | Ablations | Component removal studies |

## Citation

```bibtex
@article{yourname2026tensorgate,
  title={Your Paper Title},
  author={Your Name and Collaborator Name},
  year={2026}
}
```

## License

MIT