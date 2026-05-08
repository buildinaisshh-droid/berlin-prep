
"""
day03_bandpass_filter.py
------------------------
Implements a Butterworth bandpass filter using scipy.signal.butter + filtfilt.
Applied to the mixed signal (10 Hz + 20 Hz + noise) from day02, across all 10 patients.
Demonstrates: filter design, zero-phase filtering, effect of filter order.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, freqz
from pathlib import Path

rng     = np.random.default_rng(42)
FS      = 1000
N_PAT   = 10
OUT_DIR = Path("day03_plots")
OUT_DIR.mkdir(exist_ok=True)

def make_mixed(n_samples, fs, rng):
    t = np.arange(n_samples) / fs
    return t, (np.sin(2 * np.pi * 10 * t) +
               0.5 * np.sin(2 * np.pi * 20 * t) +
               rng.normal(0, 0.3, n_samples))

patients = {}
for pid in range(1, N_PAT + 1):
    n = rng.integers(5000, 15001)
    t, sig = make_mixed(n, FS, rng)
    patients[pid] = {"t": t, "signal": sig, "n_samples": n}

def bandpass(signal, lowcut, highcut, fs, order=4):
    nyq = fs / 2
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype="band")
    return filtfilt(b, a, signal)

FILTERS = [
    {"label": "8-12 Hz  (isolate 10 Hz)",  "low": 8,  "high": 12, "color": "#4C72B0"},
    {"label": "18-22 Hz (isolate 20 Hz)",  "low": 18, "high": 22, "color": "#55A868"},
    {"label": "5-25 Hz  (pass both)",      "low": 5,  "high": 25, "color": "#DD8452"},
]

for pid, p in patients.items():
    for f in FILTERS:
        p[f["label"]] = bandpass(p["signal"], f["low"], f["high"], FS, order=4)
    print(f"Patient {pid:02d}: filtered")

SHOW_S = 0.5
for pid in range(1, 4):
    p = patients[pid]
    mask = p["t"] <= SHOW_S
    fig, axes = plt.subplots(len(FILTERS) + 1, 1, figsize=(11, 8), sharex=True)
    fig.suptitle(f"Patient {pid:02d} - Bandpass Filtering", fontsize=12, fontweight="bold")
    axes[0].plot(p["t"][mask], p["signal"][mask], color="gray", linewidth=0.9, alpha=0.8)
    axes[0].set_title("Raw mixed signal (10+20 Hz + noise)", fontsize=9, loc="left")
    axes[0].set_ylabel("Amp")
    axes[0].grid(alpha=0.3)
    for ax, f in zip(axes[1:], FILTERS):
        ax.plot(p["t"][mask], p[f["label"]][mask], color=f["color"], linewidth=1.0)
        ax.set_title(f["label"], fontsize=9, loc="left")
        ax.set_ylabel("Amp")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    fig.savefig(OUT_DIR / f"patient_{pid:02d}_filtered.png", dpi=130, bbox_inches="tight")
    plt.close()
    print(f"Saved patient_{pid:02d}_filtered.png")

p1 = patients[1]
mask = p1["t"] <= SHOW_S
orders = [2, 4, 8]
colors = ["#9467BD", "#4C72B0", "#D62728"]
fig, axes = plt.subplots(len(orders) + 1, 1, figsize=(11, 8), sharex=True)
fig.suptitle("Filter Order Comparison - 8-12 Hz bandpass, Patient 01", fontsize=12, fontweight="bold")
axes[0].plot(p1["t"][mask], p1["signal"][mask], color="gray", linewidth=0.9)
axes[0].set_title("Raw signal", fontsize=9, loc="left")
axes[0].set_ylabel("Amp")
axes[0].grid(alpha=0.3)
for ax, order, color in zip(axes[1:], orders, colors):
    filtered = bandpass(p1["signal"], 8, 12, FS, order=order)
    ax.plot(p1["t"][mask], filtered[mask], color=color, linewidth=1.0)
    ax.set_title(f"Order {order}", fontsize=9, loc="left")
    ax.set_ylabel("Amp")
    ax.grid(alpha=0.3)
axes[-1].set_xlabel("Time (s)")
plt.tight_layout()
fig.savefig(OUT_DIR / "order_comparison.png", dpi=130, bbox_inches="tight")
plt.close()
print("Saved order_comparison.png")

fig, ax = plt.subplots(figsize=(9, 4))
for f in FILTERS:
    nyq = FS / 2
    b, a = butter(4, [f["low"] / nyq, f["high"] / nyq], btype="band")
    w, h = freqz(b, a, worN=2000, fs=FS)
    ax.plot(w, 20 * np.log10(abs(h) + 1e-10), label=f["label"], color=f["color"], linewidth=1.5)
ax.set_xlim(0, 50)
ax.set_ylim(-80, 5)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Gain (dB)")
ax.set_title("Frequency response - all three bandpass filters (order 4)", fontweight="bold")
ax.axhline(-3, color="black", linestyle="--", linewidth=0.8, label="-3 dB")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
plt.tight_layout()
fig.savefig(OUT_DIR / "frequency_response.png", dpi=130, bbox_inches="tight")
plt.close()
print("Saved frequency_response.png")

print("\ndone.")
