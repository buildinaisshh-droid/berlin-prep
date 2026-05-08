"""
day02_signal_sim.py
-------------------
Simulates 10 patients, each with a recording of random length (5000-15000 samples).
Generates three signal types per patient:
  - Pure sine wave
  - Gaussian noise
  - Mixed: 10 Hz + 20 Hz + Gaussian noise
Saves per-patient plots and a summary plot.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

rng     = np.random.default_rng(42)
FS      = 1000
N_PAT   = 10
OUT_DIR = Path("day02_plots")
OUT_DIR.mkdir(exist_ok=True)

def make_signals(n_samples, fs, rng):
    t = np.arange(n_samples) / fs
    pure_sine = np.sin(2 * np.pi * 10 * t)
    noise = rng.normal(0, 1, n_samples)
    mixed = (np.sin(2 * np.pi * 10 * t) +
             0.5 * np.sin(2 * np.pi * 20 * t) +
             rng.normal(0, 0.3, n_samples))
    return t, pure_sine, noise, mixed

patients = {}
for pid in range(1, N_PAT + 1):
    n = rng.integers(5000, 15001)
    t, sine, noise, mixed = make_signals(n, FS, rng)
    patients[pid] = {
        "n_samples": n,
        "duration_s": n / FS,
        "t": t,
        "pure_sine": sine,
        "noise": noise,
        "mixed": mixed,
    }
    print(f"Patient {pid:02d}: {n} samples ({n/FS:.2f}s)")

COLORS = {"pure_sine": "#4C72B0", "noise": "#DD8452", "mixed": "#55A868"}
LABELS = {"pure_sine": "Pure Sine (10 Hz)", "noise": "Gaussian Noise", "mixed": "Mixed (10+20 Hz + noise)"}
SHOW_S = 0.5

for pid, p in patients.items():
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=False)
    fig.suptitle(f"Patient {pid:02d}  —  {p['n_samples']} samples  ({p['duration_s']:.2f}s)",
                 fontsize=12, fontweight="bold")
    mask = p["t"] <= SHOW_S
    for ax, key in zip(axes, ["pure_sine", "noise", "mixed"]):
        ax.plot(p["t"][mask], p[key][mask], color=COLORS[key], linewidth=0.9)
        ax.set_ylabel("Amplitude", fontsize=8)
        ax.set_title(LABELS[key], fontsize=9, loc="left")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    path = OUT_DIR / f"patient_{pid:02d}.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")

fig = plt.figure(figsize=(13, 7))
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

ax_bar = fig.add_subplot(gs[0, :])
durations = [p["duration_s"] for p in patients.values()]
bars = ax_bar.bar(range(1, N_PAT + 1), durations, color="#4C72B0", alpha=0.8, edgecolor="white")
ax_bar.axhline(np.mean(durations), color="crimson", linestyle="--", linewidth=1.2, label=f"Mean {np.mean(durations):.1f}s")
ax_bar.set_xlabel("Patient")
ax_bar.set_ylabel("Duration (s)")
ax_bar.set_title("A  Recording duration per patient", fontweight="bold")
ax_bar.set_xticks(range(1, N_PAT + 1))
ax_bar.legend(fontsize=9)
ax_bar.grid(axis="y", alpha=0.3)

ax_mix = fig.add_subplot(gs[1, 0])
for pid, p in patients.items():
    mask = p["t"] <= 0.3
    ax_mix.plot(p["t"][mask], p["mixed"][mask], alpha=0.4, linewidth=0.7)
ax_mix.set_xlabel("Time (s)")
ax_mix.set_ylabel("Amplitude")
ax_mix.set_title("B  Mixed signal overlay (all patients, 0.3s)", fontweight="bold")
ax_mix.grid(alpha=0.3)

ax_std = fig.add_subplot(gs[1, 1])
stds = [p["noise"].std() for p in patients.values()]
ax_std.bar(range(1, N_PAT + 1), stds, color="#DD8452", alpha=0.8, edgecolor="white")
ax_std.axhline(1.0, color="black", linestyle="--", linewidth=1, label="Expected std=1")
ax_std.set_xlabel("Patient")
ax_std.set_ylabel("Std")
ax_std.set_title("C  Noise std per patient", fontweight="bold")
ax_std.set_xticks(range(1, N_PAT + 1))
ax_std.legend(fontsize=9)
ax_std.grid(axis="y", alpha=0.3)

fig.suptitle("Day 02 — Synthetic Signal Simulation Summary", fontsize=13, fontweight="bold")
summary_path = OUT_DIR / "summary.png"
fig.savefig(summary_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved summary -> {summary_path}")
print("done.")
