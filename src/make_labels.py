import os
import json
import numpy as np
from typing import Tuple
from src.utils import make_windows
from src.df_to_features import load_folder_to_dataset

DATA_DIR = "data"
OUT_DIR = "output"
W = 128  # must match config.yaml window_size
FEATURES = ["C1", "C2", "C3", "C4"]
ADD_DELTAS = True


def _dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
	"""Compute DTW distance between two multivariate sequences a and b.
	a, b: arrays of shape (T, F) and (T2, F). Uses Euclidean distance between frames.
	Returns the scalar DTW cost (float).
	"""
	# classic dynamic programming implementation
	a = np.asarray(a, dtype=np.float32)
	b = np.asarray(b, dtype=np.float32)
	n, m = a.shape[0], b.shape[0]
	# cost matrix with +inf padding
	D = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
	D[0, 0] = 0.0
	for i in range(1, n + 1):
		ai = a[i - 1]
		for j in range(1, m + 1):
			bj = b[j - 1]
			d = float(np.linalg.norm(ai - bj))
			D[i, j] = d + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
	return float(D[n, m])


def calibrate_threshold(scores: np.ndarray, lower_quantile: float = 0.5) -> Tuple[float, float, float]:
	"""Robustly estimate mu and sigma from the lower quantile of scores to avoid anomalies.
	Returns (mu, sigma, thr) where thr = mu + 2*sigma.
	"""
	scores = np.asarray(scores, dtype=np.float32)
	if scores.size == 0:
		raise ValueError("Empty scores array for calibration")
	q = float(np.quantile(scores, lower_quantile))
	normal_scores = scores[scores <= q]
	if normal_scores.size < max(3, int(0.05 * scores.size)):
		# not enough "low" samples: fall back to using all scores but use median-based robust estimates
		mu = float(np.median(scores))
		sigma = float(np.sqrt(np.mean((scores - mu) ** 2)))
	else:
		mu = float(np.mean(normal_scores))
		sigma = float(np.std(normal_scores))
	thr = mu + 2.0 * sigma
	return mu, sigma, thr


def main():
	# 1) Rebuild the same feature matrix used by training
	M, names, perlog = load_folder_to_dataset(DATA_DIR, FEATURES, add_deltas=ADD_DELTAS)
	X = make_windows(M, W)  # (N,T,F)
	N = int(X.shape[0])
	if N == 0:
		raise RuntimeError("No windows created from data; check DATA_DIR and window size")

	# 2) Build a baseline template (use median across windows for robustness)
	template = np.median(X, axis=0)  # (T,F)

	# compute DTW scores (distance to template) per window
	scores = np.array([_dtw_distance(X[i], template) for i in range(N)], dtype=np.float32)

	# calibrate threshold using the lower half of scores (assume most windows are normal)
	mu, sigma, thr = calibrate_threshold(scores, lower_quantile=0.5)

	labels = (scores > thr).astype(np.float32)  # 1 = anomaly, 0 = normal

	# 3) Save to output/dataset/labels.npy
	os.makedirs(os.path.join(OUT_DIR, "dataset"), exist_ok=True)
	out_path = os.path.join(OUT_DIR, "dataset", "labels.npy")
	np.save(out_path, labels)

	# print summary
	print(f"labels.npy saved: {out_path}")
	print(f"windows: {N}, anomalies: {int(labels.sum())}, positive rate: {labels.mean():.4f}")
	print(f"calibration: mu={mu:.6f}, sigma={sigma:.6f}, thr={thr:.6f}")


if __name__ == "__main__":
	main()
