"""
day01_python_audit.py
---------------------
Demonstrates: CSV loading, groupby + filtering + reshape, plot saving.
Uses a synthetic neuroscience-flavored dataset (trial reaction times by
subject and condition) so the operations are meaningful, not arbitrary.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

# ── 0. Reproducibility ────────────────────────────────────────────────────────
rng = np.random.default_rng(42)

# ── 1. Generate + save synthetic CSV ─────────────────────────────────────────
N_SUBJECTS = 8
CONDITIONS  = ["rest", "motor_imagery", "active_movement"]
TRIALS_PER  = 30

records = []
for subj in range(1, N_SUBJECTS + 1):
    for cond in CONDITIONS:
        base = {"rest": 320, "motor_imagery": 390, "active_movement": 440}[cond]
        rts  = rng.normal(loc=base, scale=35, size=TRIALS_PER)
        for trial, rt in enumerate(rts, 1):
            records.append({
                "subject": f"S{subj:02d}",
                "condition": cond,
                "trial": trial,
                "reaction_time_ms": round(rt, 2),
                # inject a few outliers
                "valid": rt < base + 3 * 35,
            })

raw = pd.DataFrame(records)
csv_path = Path("berlin_prep_day01_data.csv")
raw.to_csv(csv_path, index=False)
print(f"[1] Saved synthetic CSV → {csv_path}  ({len(raw)} rows)")

# ── 2. Load ───────────────────────────────────────────────────────────────────
df = pd.read_csv(csv_path)
print(f"[2] Loaded: {df.shape[0]} rows × {df.shape[1]} cols")
print(df.dtypes, "\n")

# ── 3. Filter ─────────────────────────────────────────────────────────────────
df_clean = df[df["valid"]].copy()
n_dropped = len(df) - len(df_clean)
print(f"[3] Filtered outliers: kept {len(df_clean)} rows, dropped {n_dropped}")

# ── 4. Groupby + aggregate ────────────────────────────────────────────────────
summary = (
    df_clean
    .groupby(["subject", "condition"])["reaction_time_ms"]
    .agg(mean_rt="mean", std_rt="std", n_trials="count")
    .reset_index()
)
print(f"[4] Grouped summary ({len(summary)} rows):\n{summary.head(6)}\n")

# ── 5. Reshape: long → wide (pivot) ──────────────────────────────────────────
wide = summary.pivot(index="subject", columns="condition", values="mean_rt")
wide.columns.name = None          # cosmetic
wide = wide[CONDITIONS]           # enforce meaningful column order
print(f"[5] Wide (pivoted) table:\n{wide.round(1)}\n")

# ── 6. Plot ───────────────────────────────────────────────────────────────────
CMAP   = ["#4C72B0", "#DD8452", "#55A868"]   # colorblind-friendly
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
fig.suptitle("Berlin Prep · Day 01 · Reaction Time Audit", fontsize=13, fontweight="bold")

# --- panel A: grouped bar (per-subject mean RT) ---
ax = axes[0]
x  = np.arange(N_SUBJECTS)
w  = 0.25
for i, (cond, color) in enumerate(zip(CONDITIONS, CMAP)):
    vals = wide[cond].values
    ax.bar(x + i * w, vals, width=w, label=cond.replace("_", " ").title(),
           color=color, alpha=0.85, edgecolor="white", linewidth=0.6)

ax.set_xticks(x + w)
ax.set_xticklabels(wide.index, fontsize=8)
ax.set_ylabel("Mean RT (ms)")
ax.set_title("A  Per-subject mean RT by condition")
ax.legend(fontsize=8, framealpha=0.4)
ax.yaxis.set_minor_locator(mticker.AutoMinorLocator())
ax.grid(axis="y", which="both", alpha=0.3)

# --- panel B: condition-level box plot (distribution) ---
ax2 = axes[1]
plot_data = [df_clean.loc[df_clean["condition"] == c, "reaction_time_ms"].values
             for c in CONDITIONS]
bp = ax2.boxplot(plot_data, patch_artist=True, widths=0.45,
                 medianprops=dict(color="black", linewidth=1.8))
for patch, color in zip(bp["boxes"], CMAP):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)

ax2.set_xticklabels([c.replace("_", "\n").title() for c in CONDITIONS], fontsize=9)
ax2.set_ylabel("RT (ms)")
ax2.set_title("B  RT distribution across conditions")
ax2.grid(axis="y", alpha=0.3)

plt.tight_layout()
plot_path = Path("day01_rt_audit.png")
fig.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"[6] Plot saved → {plot_path}")
print("\n✓ day01_python_audit.py complete.")
