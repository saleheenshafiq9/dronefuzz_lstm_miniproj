import os, yaml, json, numpy as np, pandas as pd
from argparse import ArgumentParser
from joblib import dump, load
from sklearn.preprocessing import MinMaxScaler

from .df_to_features import load_folder_to_dataset, read_df_bin_rcou, RCOU_FIELDS
from .train import train_oracle
from .visualize import save_servo_plot, save_diff_plot

def main():
    ap = ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    feature_fields = cfg.get("feature_fields", ["C1","C2","C3","C4"])
    add_deltas = bool(cfg.get("add_deltas", True))
    window_size = int(cfg.get("window_size", 128))

    # Load data (concatenated for training + per-log dict for figures)
    big_M, names, perlog = load_folder_to_dataset(args.data_dir, feature_fields, add_deltas=add_deltas)

    # Train LSTM oracle (classifier if labels exist, else AE)
    model, scaler, meta = train_oracle(big_M, window_size, args.out_dir, cfg)

    # ---- Baseline for figures (computed on raw, non-delta channels)
    # Use only the first |feature_fields| columns (raw channels) for baseline stats
    raw_concat = np.concatenate([perlog[n][:, :len(feature_fields)] for n in names], axis=0)
    baseline_mean = raw_concat.mean(axis=0)
    baseline_std  = raw_concat.std(axis=0) + 1e-6

    figs_dir = os.path.join(args.out_dir, "figs")
    os.makedirs(figs_dir, exist_ok=True)

    for n in names:
        # reload df for time axis
        bin_path = None
        for ext in (".BIN",".bin"):
            candidate = os.path.join(args.data_dir, n+ext)
            if os.path.exists(candidate):
                bin_path = candidate; break
        if bin_path is None:
            continue
        df = read_df_bin_rcou(bin_path)
        time_s = df["t"].values if "t" in df.columns else np.arange(len(df))
        M_raw = df[feature_fields].values.astype(np.float32)

        out1 = os.path.join(figs_dir, f"{n}_servos.png")
        out2 = os.path.join(figs_dir, f"{n}_diff.png")
        save_servo_plot(time_s, M_raw, feature_fields, out1)
        save_diff_plot(time_s, M_raw, baseline_mean, baseline_std, feature_fields, out2)

    # Save a small manifest
    with open(os.path.join(args.out_dir,"manifest.json"),"w") as f:
        json.dump({
            "logs": names,
            "figs_dir": "figs/",
            "feature_fields": feature_fields,
            "meta": meta
        }, f, indent=2)

if __name__ == "__main__":
    main()
