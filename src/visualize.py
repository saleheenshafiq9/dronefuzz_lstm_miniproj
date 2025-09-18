import os, numpy as np, matplotlib.pyplot as plt
from typing import List

def save_servo_plot(time_s: np.ndarray, M_raw: np.ndarray, fields: List[str], out_png: str):
    plt.figure(figsize=(10,4))
    for i, f in enumerate(fields):
        if i < M_raw.shape[1]:
            plt.plot(time_s, M_raw[:,i], label=f)
    plt.xlabel("time (s)"); plt.ylabel("servo pwm"); plt.legend(loc="best")
    plt.tight_layout(); plt.savefig(out_png); plt.close()

def save_diff_plot(time_s: np.ndarray, M_raw: np.ndarray, baseline_mean: np.ndarray, baseline_std: np.ndarray, fields: List[str], out_png: str):
    plt.figure(figsize=(10,4))
    for i, f in enumerate(fields):
        if i < M_raw.shape[1]:
            mu = baseline_mean[i]; sd = baseline_std[i]
            plt.fill_between(time_s, mu-2*sd, mu+2*sd, alpha=0.2)
            plt.plot(time_s, M_raw[:,i], label=f)
    plt.xlabel("time (s)"); plt.ylabel("servo pwm"); plt.title("Baseline diff (±2σ shaded)")
    plt.legend(loc="best"); plt.tight_layout(); plt.savefig(out_png); plt.close()
