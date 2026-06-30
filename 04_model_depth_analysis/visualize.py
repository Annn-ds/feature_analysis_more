#!/usr/bin/env python3
"""Phase 3 — Model 2 vs Model 4: Why does it work?

Analyses:
  fig1 — Zero-out ablation: R² drop when dimensions zeroed by magnitude
  fig2 — Layer sensitivity: add Gaussian noise to feature dimensions, measure R² drop
  fig3 — Feature cluster separation: intra- vs inter-cluster distance by magnitude bin
  fig4 — Dimension-wise correlation: which dims of Model4 carry motion signal?

Usage:
    python3 visualize.py [--n-samples 20000] [--shards-dir PATH]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

SCRIPT_DIR  = Path(__file__).resolve().parent
FIGURES_DIR = SCRIPT_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

SHARDS_DIR = Path("/data/minhdo/datasets/libero10_features/libero10_features")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150,
})

COLORS = {
    "model2":   "#1a7a6f",
    "model4":   "#2a9d8f",
    "gt_depth": "#f4a261",
    "rgb":      "#7bafd4",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_features(shards_dir: Path, n_samples: int, seed: int = 42) -> dict:
    import torch
    files = sorted(shards_dir.glob("*.pt"))
    parts = [torch.load(f, map_location="cpu") for f in files]

    def _cat(key):
        return torch.cat([p[key] for p in parts if key in p], dim=0).numpy().astype(np.float32)

    all_feats = {
        "model4":    _cat("z_depth_feature_pred_model4"),
        "model2":    _cat("z_depth_feature_pred_model2"),
        "gt_depth":  _cat("z_depth_feature_gt"),
        "rgb":       _cat("z_rgb_feature_input"),
        "magnitude": _cat("magnitude"),
        "video_id":  [v for p in parts for v in p["video_id"]],
    }
    print(f"[load] total: {len(all_feats['magnitude'])} rows")

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(all_feats["magnitude"]), size=min(n_samples, len(all_feats["magnitude"])), replace=False)
    return {k: (v[idx] if isinstance(v, np.ndarray) else [v[i] for i in idx])
            for k, v in all_feats.items()}


def _grouped_split(video_ids, seed=42, test_frac=0.2):
    unique_vids = sorted(set(video_ids))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_vids)
    n_test = max(1, int(len(unique_vids) * test_frac))
    test_vids = set(unique_vids[:n_test])
    train_idx = [i for i, v in enumerate(video_ids) if v not in test_vids]
    test_idx  = [i for i, v in enumerate(video_ids) if v in test_vids]
    return np.array(train_idx), np.array(test_idx)


def _r2(y_true, y_pred):
    ss_res = ((y_true - y_pred) ** 2).sum()
    ss_tot = ((y_true - y_true.mean()) ** 2).sum()
    return 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def _fit_ridge(X_tr, y_tr, X_te, y_te):
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler()
    X_tr_ = sc.fit_transform(X_tr)
    X_te_ = sc.transform(X_te)
    m = RidgeCV(alphas=[1e-4, 1e-2, 1, 100]).fit(X_tr_, y_tr)
    return _r2(y_te, m.predict(X_te_))


# ---------------------------------------------------------------------------
# Figure 1 — Zero-out ablation
# ---------------------------------------------------------------------------

def fig1_zero_out_ablation(feats: dict) -> None:
    """Zero out top-k% dimensions (by variance) and measure R² degradation."""
    y = feats["magnitude"]
    train_idx, test_idx = _grouped_split(feats["video_id"])

    spaces = [
        ("model4",   "Model 4", COLORS["model4"]),
        ("model2",   "Model 2", COLORS["model2"]),
        ("gt_depth", "GT depth", COLORS["gt_depth"]),
    ]
    fracs = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]

    print("[fig1] zero-out ablation...")
    fig, ax = plt.subplots(figsize=(9, 5))

    for key, label, color in spaces:
        X = feats[key].copy()
        # Sort dims by variance (high-variance dims first)
        dim_vars = X.var(axis=0)
        sorted_dims = np.argsort(dim_vars)[::-1]
        r2_full = _fit_ridge(X[train_idx], y[train_idx], X[test_idx], y[test_idx])

        r2s = []
        for frac in fracs:
            X_ab = X.copy()
            n_zero = int(frac * X.shape[1])
            if n_zero > 0:
                X_ab[:, sorted_dims[:n_zero]] = 0.0
            r2s.append(_fit_ridge(X_ab[train_idx], y[train_idx], X_ab[test_idx], y[test_idx]))
        ax.plot([f * 100 for f in fracs], r2s, "o-", color=color, label=f"{label} (full R²={r2_full:.3f})", linewidth=2)
        print(f"  {key}: full R²={r2_full:.4f}")

    ax.set_xlabel("% of highest-variance dimensions zeroed out")
    ax.set_ylabel("R² (test)")
    ax.set_title("Zero-out Ablation — Feature Robustness\n"
                 "Steeper drop = motion info concentrated in top dims",
                 fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xlim(0, 100)
    fig.tight_layout()
    out = FIGURES_DIR / "fig1_zero_out_ablation.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {out.name}")


# ---------------------------------------------------------------------------
# Figure 2 — Gaussian noise sensitivity
# ---------------------------------------------------------------------------

def fig2_noise_sensitivity(feats: dict) -> None:
    """Add Gaussian noise at increasing σ and measure R² drop."""
    y = feats["magnitude"]
    train_idx, test_idx = _grouped_split(feats["video_id"])

    spaces = [
        ("model4",   "Model 4", COLORS["model4"]),
        ("model2",   "Model 2", COLORS["model2"]),
        ("gt_depth", "GT depth", COLORS["gt_depth"]),
    ]
    noise_levels = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]

    print("[fig2] noise sensitivity...")
    fig, ax = plt.subplots(figsize=(9, 5))
    rng = np.random.default_rng(42)

    for key, label, color in spaces:
        X = feats[key]
        std = X.std()  # feature std for relative scaling
        r2s = []
        for sigma in noise_levels:
            X_noisy = X + rng.normal(0, sigma * std, X.shape).astype(np.float32)
            r2s.append(_fit_ridge(X_noisy[train_idx], y[train_idx], X_noisy[test_idx], y[test_idx]))
        ax.plot(noise_levels, r2s, "o-", color=color, label=label, linewidth=2)
        print(f"  {key}: R²@σ=0: {r2s[0]:.4f}, R²@σ=1: {r2s[4]:.4f}")

    ax.set_xlabel("Noise σ (relative to feature std)")
    ax.set_ylabel("R² (test)")
    ax.set_title("Noise Sensitivity — Feature Robustness\n"
                 "Slower decay = more distributed / robust encoding",
                 fontweight="bold")
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = FIGURES_DIR / "fig2_noise_sensitivity.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {out.name}")


# ---------------------------------------------------------------------------
# Figure 3 — Cluster separation by magnitude bin
# ---------------------------------------------------------------------------

def fig3_cluster_separation(feats: dict) -> None:
    """Bin samples by magnitude → measure intra vs inter cluster distance."""
    from sklearn.metrics.pairwise import euclidean_distances

    y = feats["magnitude"]
    n_bins = 5
    bins = np.percentile(y, np.linspace(0, 100, n_bins + 1))
    bin_labels = np.digitize(y, bins[1:-1])  # 0..n_bins-1

    spaces = [
        ("model4",   "Model 4", COLORS["model4"]),
        ("model2",   "Model 2", COLORS["model2"]),
        ("gt_depth", "GT depth", COLORS["gt_depth"]),
        ("rgb",      "RGB",      COLORS["rgb"]),
    ]

    print("[fig3] cluster separation...")

    def _separation(X):
        # Subsample for efficiency
        rng = np.random.default_rng(42)
        idx = rng.choice(len(X), size=min(2000, len(X)), replace=False)
        X_s, bins_s = X[idx], bin_labels[idx]
        # Intra: mean distance within same bin
        intra = []
        inter = []
        for b in range(n_bins):
            in_b  = np.where(bins_s == b)[0]
            out_b = np.where(bins_s != b)[0]
            if len(in_b) < 2 or len(out_b) < 2:
                continue
            intra.append(euclidean_distances(X_s[in_b[:50]]).mean())
            inter.append(euclidean_distances(X_s[in_b[:50]], X_s[out_b[:50]]).mean())
        return np.mean(intra), np.mean(inter)

    results = []
    for key, label, color in spaces:
        intra, inter = _separation(feats[key])
        sep_ratio = inter / intra if intra > 0 else float("nan")
        results.append((label, color, intra, inter, sep_ratio))
        print(f"  {key}: intra={intra:.4f}  inter={inter:.4f}  ratio={sep_ratio:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    labels, colors, intras, inters, ratios = zip(*results)
    x = np.arange(len(results))

    # Intra vs Inter
    ax = axes[0]
    ax.bar(x - 0.2, intras, width=0.35, color=colors, alpha=0.55, label="Intra-bin (same magnitude)", zorder=3)
    ax.bar(x + 0.2, inters, width=0.35, color=colors, label="Inter-bin (diff magnitude)", zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Mean Euclidean distance")
    ax.set_title("Intra vs Inter-cluster Distance\n(by magnitude bin)", fontweight="bold")
    ax.legend(fontsize=9)

    # Separation ratio
    ax = axes[1]
    bars = ax.bar(x, ratios, color=colors, zorder=3, width=0.5)
    for bar, v in zip(bars, ratios):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.005,
                f"{v:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Inter / Intra distance ratio\n(higher = better class separation)")
    ax.set_title("Cluster Separation Score\n(measures motion-aware structure)", fontweight="bold")

    fig.suptitle("Cluster Separation by Translation Magnitude Bins", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = FIGURES_DIR / "fig3_cluster_separation.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {out.name}")


# ---------------------------------------------------------------------------
# Figure 4 — Top motion-informative dimensions (Model 4 vs GT depth)
# ---------------------------------------------------------------------------

def fig4_dimension_correlation(feats: dict) -> None:
    """Compute per-dimension Pearson correlation with magnitude."""
    y = feats["magnitude"]

    spaces = [
        ("model4",   "Model 4 predicted depth", COLORS["model4"]),
        ("gt_depth", "GT depth feature",        COLORS["gt_depth"]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    for ax, (key, title, color) in zip(axes, spaces):
        X = feats[key]
        # Per-dim Pearson correlation with magnitude
        corrs = np.array([np.corrcoef(X[:, d], y)[0, 1] for d in range(X.shape[1])])
        corrs_sorted = np.sort(np.abs(corrs))[::-1]

        # Distribution of |corr|
        ax.hist(np.abs(corrs), bins=50, color=color, alpha=0.8, edgecolor="white")
        ax.axvline(np.abs(corrs).mean(), color="black", linestyle="--",
                   label=f"mean |r|={np.abs(corrs).mean():.4f}")
        ax.axvline(np.percentile(np.abs(corrs), 95), color="red", linestyle=":",
                   label=f"95th pct={np.percentile(np.abs(corrs), 95):.4f}")
        ax.set_xlabel("|Pearson r| with magnitude")
        ax.set_ylabel("Number of dimensions")
        ax.set_title(f"{title}\n({X.shape[1]} dims)", fontweight="bold")
        ax.legend(fontsize=9)

    fig.suptitle("Per-Dimension Correlation with Translation Magnitude\n"
                 "Wider/taller distribution = more dims carry motion signal",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = FIGURES_DIR / "fig4_dimension_correlation.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {out.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-samples", type=int, default=15000)
    ap.add_argument("--shards-dir", default=str(SHARDS_DIR))
    args = ap.parse_args()

    print(f"[04_model_depth_analysis] n_samples={args.n_samples}")
    feats = load_features(Path(args.shards_dir), args.n_samples)

    fig1_zero_out_ablation(feats)
    fig2_noise_sensitivity(feats)
    fig3_cluster_separation(feats)
    fig4_dimension_correlation(feats)

    print(f"\n[done] figures saved to: {FIGURES_DIR}")
    for f in sorted(FIGURES_DIR.glob("*.png")):
        print(f"  {f.name}")
