#!/usr/bin/env python3
"""Visualize geometric motion probe results (Track A + Track B).

Generates figures into ./figures/ subfolder (relative to this script).

Usage:
    python3 visualize.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

SCRIPT_DIR  = Path(__file__).resolve().parent
FIGURES_DIR = SCRIPT_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

TRACK_A_ROOT = Path("/data/minhdo/outputs/lapa-geo-correlation/track_a_20260625")
TRACK_B_CSV  = Path("/data/minhdo/outputs/lapa-geo-correlation/outputs/"
                    "libero3_grouped_probe_20260627_001826/summary.csv")
TRACK_B_NPZ  = TRACK_B_CSV.parent / "predictions.npz"

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "figure.dpi":        150,
})

COLORS = {
    "rgb":        "#7bafd4",
    "depth_gt":   "#f4a261",
    "depth_pred": "#2a9d8f",
    "baseline":   "#cccccc",
}

# ---------------------------------------------------------------------------
# Load Track A data
# ---------------------------------------------------------------------------

_TRACK_A_CELLS = {
    "A_rgb_prevq":   ("RGB pre-VQ (64d)",    "rgb"),
    "B_rgb_postvq":  ("RGB post-VQ (64d)",   "rgb"),
    "C_depth_prevq": ("Depth pre-VQ (1024d)", "depth_gt"),
    "D_depth_postvq":("Depth post-VQ (32d)",  "depth_gt"),
}


def _load_track_a() -> pd.DataFrame:
    rows = []
    for cell_key, (label, color_key) in _TRACK_A_CELLS.items():
        for split in ("libero100_test", "calvin_validation"):
            folder = TRACK_A_ROOT / f"{cell_key}__{split}"
            csv = folder / "summary.csv"
            if not csv.exists():
                print(f"  [WARN] missing: {csv}")
                continue
            df = pd.read_csv(csv)
            mag_row = df[df["target"] == "translation_mag_mm"]
            if mag_row.empty:
                continue
            r = mag_row.iloc[0]
            rows.append({
                "cell":       cell_key,
                "label":      label,
                "color_key":  color_key,
                "split":      split,
                "r2_ridge":   float(r.get("r2_linear", np.nan)),
                "r2_mlp":     float(r.get("r2_mlp", np.nan)),
                "mae_ridge":  float(r.get("mae_linear", np.nan)),
                "mae_mlp":    float(r.get("mae_mlp", np.nan)),
                "baseline_mae": float(r.get("baseline_mae", np.nan)),
            })
    return pd.DataFrame(rows)


def _load_track_b() -> pd.DataFrame:
    df = pd.read_csv(TRACK_B_CSV)
    df = df[df["feature_mode"] != "<baseline_mean>"].copy()
    label_map = {
        "feature_model2": "Model 2 pred.\ndepth (1024d)",
        "feature_model4": "Model 4 pred.\ndepth (1024d)",
        "z_depth_feature": "GT depth feat.\n(1024d)",
        "z_depth_indices": "GT depth codes\n(32d one-hot)",
    }
    color_map = {
        "feature_model2": "depth_pred",
        "feature_model4": "depth_pred",
        "z_depth_feature": "depth_gt",
        "z_depth_indices": "depth_gt",
    }
    df["label"]     = df["feature_mode"].map(label_map)
    df["color_key"] = df["feature_mode"].map(color_map)
    return df


# ---------------------------------------------------------------------------
# Figure 1 — Track A: R² comparison bar chart (LIBERO + CALVIN side by side)
# ---------------------------------------------------------------------------

def fig1_track_a_r2(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
    splits = [("libero100_test", "LIBERO-100 test\n(10,121 frames)"),
              ("calvin_validation", "CALVIN validation\n(210 frames)")]

    for ax, (split, split_title) in zip(axes, splits):
        sub = df[df["split"] == split].copy()
        if sub.empty:
            ax.set_title(split_title)
            continue

        x = np.arange(len(sub))
        bars_r = ax.bar(x - 0.2, sub["r2_ridge"], width=0.35,
                        color=[COLORS[c] for c in sub["color_key"]],
                        label="Ridge", zorder=3)
        bars_m = ax.bar(x + 0.2, sub["r2_mlp"],   width=0.35,
                        color=[COLORS[c] for c in sub["color_key"]],
                        alpha=0.55, hatch="//", label="MLP", zorder=3)

        # value labels
        for bar in list(bars_r) + list(bars_m):
            h = bar.get_height()
            if np.isfinite(h):
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                        f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)

        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["label"], fontsize=9.5)
        ax.set_ylabel("R² (translation magnitude)")
        ax.set_title(split_title, fontweight="bold")
        ax.set_ylim(min(-0.05, sub[["r2_ridge","r2_mlp"]].min().min() - 0.05),
                    sub[["r2_ridge","r2_mlp"]].max().max() + 0.12)

    # shared legend
    patches = [
        mpatches.Patch(color=COLORS["rgb"],      label="RGB features"),
        mpatches.Patch(color=COLORS["depth_gt"], label="Depth features (GT)"),
        mpatches.Patch(facecolor="white", edgecolor="black", label="Ridge (solid)"),
        mpatches.Patch(facecolor="white", edgecolor="black", hatch="//", label="MLP (hatched)"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=4, fontsize=9,
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Track A — Feature R² for Translation Magnitude Prediction",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = FIGURES_DIR / "fig1_track_a_r2_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {out.name}")


# ---------------------------------------------------------------------------
# Figure 2 — Track B: R² bar chart
# ---------------------------------------------------------------------------

def fig2_track_b_r2(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(df))

    bars_tr = ax.bar(x - 0.2, df["r2_train"], width=0.35,
                     color=[COLORS[c] for c in df["color_key"]],
                     alpha=0.55, label="Train", zorder=3)
    bars_te = ax.bar(x + 0.2, df["r2_test"],  width=0.35,
                     color=[COLORS[c] for c in df["color_key"]],
                     label="Test", zorder=3)

    for bar in list(bars_tr) + list(bars_te):
        h = bar.get_height()
        if np.isfinite(h):
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(df["label"], fontsize=9.5)
    ax.set_ylabel("R² (translation magnitude)")
    ax.set_title("Track B — LIBERO-10 val (138,090 frames, 500 videos)\n"
                 "Grouped split by video_id | Ridge regression",
                 fontweight="bold")
    ax.set_ylim(-0.05, df["r2_train"].max() + 0.12)

    patches = [
        mpatches.Patch(color=COLORS["depth_pred"], label="Predicted depth feat"),
        mpatches.Patch(color=COLORS["depth_gt"],   label="GT depth feat / codes"),
        mpatches.Patch(facecolor="white", edgecolor="black", alpha=0.55, label="Train (faded)"),
        mpatches.Patch(facecolor="white", edgecolor="black", label="Test (solid)"),
    ]
    ax.legend(handles=patches, fontsize=9, loc="upper left")
    fig.tight_layout()
    out = FIGURES_DIR / "fig2_track_b_r2_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {out.name}")


# ---------------------------------------------------------------------------
# Figure 3 — Track B: scatter plot pred vs actual (best model vs GT depth)
# ---------------------------------------------------------------------------

def fig3_track_b_scatter() -> None:
    if not TRACK_B_NPZ.exists():
        print(f"  [SKIP] fig3 — {TRACK_B_NPZ} not found")
        return

    npz = np.load(TRACK_B_NPZ)
    y_true = npz["y_test"].astype(np.float32)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    pairs = [
        ("feature_model4__ridge", "Model 4 predicted depth (R²=0.496)", COLORS["depth_pred"]),
        ("z_depth_feature__ridge", "GT depth feature (R²=0.137)",       COLORS["depth_gt"]),
    ]

    for ax, (key, title, color) in zip(axes, pairs):
        if key not in npz:
            ax.set_title(f"{title}\n(data missing)")
            continue
        y_pred = npz[key].astype(np.float32)

        # subsample for readability
        rng = np.random.default_rng(42)
        idx = rng.choice(len(y_true), size=min(5000, len(y_true)), replace=False)
        yt, yp = y_true[idx], y_pred[idx]

        ax.scatter(yt, yp, s=4, alpha=0.25, color=color, rasterized=True)
        lim = max(yt.max(), yp.max()) * 1.05
        ax.plot([0, lim], [0, lim], "k--", linewidth=1, label="y=x")
        ax.set_xlabel("True translation magnitude (mm)")
        ax.set_ylabel("Predicted (mm)")
        ax.set_title(title, fontweight="bold")
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)

        # annotate R²
        ss_res = ((yt - yp) ** 2).sum()
        ss_tot = ((yt - yt.mean()) ** 2).sum()
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        ax.text(0.05, 0.92, f"R² = {r2:.3f}", transform=ax.transAxes,
                fontsize=11, color="black",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))

    fig.suptitle("Track B — Predicted vs Actual Translation Magnitude (LIBERO-10 val)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = FIGURES_DIR / "fig3_track_b_scatter.png"
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  [OK] {out.name}")


# ---------------------------------------------------------------------------
# Figure 4 — Summary: all R² values in one ranked chart
# ---------------------------------------------------------------------------

def fig4_summary_ranked(df_a: pd.DataFrame, df_b: pd.DataFrame) -> None:
    records = []

    # Track A — LIBERO only (more samples, more reliable)
    for _, row in df_a[df_a["split"] == "libero100_test"].iterrows():
        records.append({
            "label": f"[A] {row['label']}\n(Ridge, LIBERO-100)",
            "r2":    row["r2_ridge"],
            "color_key": row["color_key"],
            "track": "A",
        })

    # Track B — test split
    b_label_map = {
        "feature_model2": "[B] Model 2 pred. depth\n(Ridge, LIBERO-10)",
        "feature_model4": "[B] Model 4 pred. depth\n(Ridge, LIBERO-10)",
        "z_depth_feature": "[B] GT depth feature\n(Ridge, LIBERO-10)",
        "z_depth_indices": "[B] GT depth codes\n(Ridge, LIBERO-10)",
    }
    for _, row in df_b.iterrows():
        lbl = b_label_map.get(row["feature_mode"], row["feature_mode"])
        records.append({
            "label": lbl,
            "r2":    row["r2_test"],
            "color_key": row["color_key"],
            "track": "B",
        })

    rdf = pd.DataFrame(records).sort_values("r2", ascending=True)

    fig, ax = plt.subplots(figsize=(9, 6))
    y = np.arange(len(rdf))
    bars = ax.barh(y, rdf["r2"],
                   color=[COLORS[c] for c in rdf["color_key"]], zorder=3)

    for bar, val in zip(bars, rdf["r2"]):
        ax.text(max(val + 0.008, 0.01), bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)

    ax.set_yticks(y)
    ax.set_yticklabels(rdf["label"], fontsize=9)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("R² (translation magnitude prediction)")
    ax.set_title("All features ranked by R² — Geometric Motion Probe",
                 fontweight="bold")
    ax.set_xlim(-0.1, 1.0)

    patches = [
        mpatches.Patch(color=COLORS["rgb"],        label="RGB features (LAPA-7B)"),
        mpatches.Patch(color=COLORS["depth_gt"],   label="Ground-truth depth features"),
        mpatches.Patch(color=COLORS["depth_pred"], label="Predicted depth features"),
    ]
    ax.legend(handles=patches, loc="lower right", fontsize=9)
    fig.tight_layout()
    out = FIGURES_DIR / "fig4_all_features_ranked.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {out.name}")


# ---------------------------------------------------------------------------
# Figure 5 — Track A: MAE reduction vs baseline
# ---------------------------------------------------------------------------

def fig5_track_a_mae(df: pd.DataFrame) -> None:
    sub = df[df["split"] == "libero100_test"].copy()
    if sub.empty:
        print("  [SKIP] fig5 — no LIBERO-100 test data")
        return

    sub["mae_reduction_ridge"] = (sub["baseline_mae"] - sub["mae_ridge"]) / sub["baseline_mae"] * 100

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(sub))
    bars = ax.bar(x, sub["mae_reduction_ridge"],
                  color=[COLORS[c] for c in sub["color_key"]], zorder=3)

    for bar, val in zip(bars, sub["mae_reduction_ridge"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.3,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=9.5)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(sub["label"], fontsize=9.5)
    ax.set_ylabel("MAE reduction vs. baseline (%)")
    ax.set_title("Track A — MAE Reduction (LIBERO-100 test, Ridge probe)",
                 fontweight="bold")

    patches = [
        mpatches.Patch(color=COLORS["rgb"],      label="RGB features"),
        mpatches.Patch(color=COLORS["depth_gt"], label="Depth features"),
    ]
    ax.legend(handles=patches, fontsize=9)
    fig.tight_layout()
    out = FIGURES_DIR / "fig5_track_a_mae_reduction.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {out.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("[visualize] Loading data...")
    df_a = _load_track_a()
    df_b = _load_track_b()
    print(f"  Track A: {len(df_a)} rows | Track B: {len(df_b)} rows")

    print("[visualize] Generating figures...")
    fig1_track_a_r2(df_a)
    fig2_track_b_r2(df_b)
    fig3_track_b_scatter()
    fig4_summary_ranked(df_a, df_b)
    fig5_track_a_mae(df_a)

    print(f"\n[done] All figures saved to: {FIGURES_DIR}")
    for f in sorted(FIGURES_DIR.glob("*.png")):
        print(f"  {f.name}")
