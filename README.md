# DroneFuzz LSTM Mini-Project (Calibration-only)

A **standalone** project that takes a folder of **ArduPilot DataFlash `.BIN` calibration logs**, trains an **LSTM classifier** (or falls back to an LSTM autoencoder if labels aren't provided), and saves **PNG figures** per log with servo timelines and baseline-diff shading (like your existing images). **No FPR/ROC plots** are produced.

## What you get
- **Models**: `output/model.pt`, `output/scaler.pkl`, `output/meta.json` (thresholds, fields, window).
- **Figures**: `output/figs/<logname>_servos.png` and `<logname>_diff.png` per `.BIN` file.

## Quickstart

1) Put your **calibration `.BIN` files** into `data/`

2) Install deps (ideally in a fresh venv):
```bash
pip install -r requirements.txt
```

3) (Optional) Edit `config.yaml` to adjust window length, feature fields, etc.

4) Run everything:
```bash
python -m src.run_all --data_dir data --out_dir output --config config.yaml
```

This will:
- Parse `.BIN` (RCOU -> C1..C4 by default)
- Build sliding windows, scale, train LSTM classifier (AE fallback)
- Compute baseline (mean/std) for servo channels
- Save per-log PNGs for servo timelines and baseline-diff.

### Notes
- If you later provide weak labels (e.g., from your DTW oracle), drop a `labels.npy` in `output/dataset/` to enable supervised classifier training.
- Parsing currently focuses on **RCOU** messages (servo outputs). You can extend `df_to_features.py` to include optical flow fields if present in your logs.
