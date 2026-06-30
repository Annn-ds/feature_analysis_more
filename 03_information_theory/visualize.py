#!/usr/bin/env python3
"""Phase 2 — Information Theory: Synergy vs Redundancy.

Questions:
  - How much MI does each feature share with translation magnitude?
  - Is RGB + Depth synergistic (combined > sum) or redundant (combined ≈ each)?
  - Does concatenating RGB + Model4 outperform either alone?

Figures:
  fig1 — MI bar chart: I(feature; magnitude) for each representation
  fig2 — R² combined probe: RGB / Depth / RGB+Depth concatenated
  fig3 — Synergy heatmap: combined R² vs individual sum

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
    "rgb":        "#7bafd4",
    "depth_gt":   "#f4a261",
    "depth_pred": "#2a9d8f",
    "combined":   "#e76f51",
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
        "model4":   _cat("z_depth_feature_pred_model4"),
        "model2":   _cat("z_depth_feature_pred_model2"),
        "gt_depth": _cat("z_depth_feature_gt"),
        "rgb":      _cat("z_rgb_feature_input"),
        "magnitude": _cat("magnitude"),
        "video_id": [v for p in parts for v in p["video_id"]],
    }
    print(f"[load] total rows: {len(all_feats['magnitude'])}")

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(all_feats["magnitude"]), size=min(n_samples, len(all_feats["magnitude"])), replace=False)
    return {k: (v[idx] if isinstance(v, np.ndarray) else [v[i] for i in idx])
            for k, v in all_feats.items()}


# ---------------------------------------------------------------------------
# Grouped train/test split (no video leakage) — mirrors probe_libero3_grouped
# ---------------------------------------------------------------------------

def _grouped_split(video_ids: list[str], seed: int = 42, test_frac: float = 0.2):
    unique_videos = sorted(set(video_ids))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_videos)
    n_test = max(1, int(len(unique_videos) * test_frac))
    test_vids = set(unique_videos[:n_test])
    train_idx = [i for i, v in enumerate(video_ids) if v not in test_vids]
    test_idx  = [i for i, v in enumerate(video_ids) if v in test_vids]
    return np.array(train_idx), np.array(test_idx)


def _r2(y_true, y_pred):
    ss_res = ((y_true - y_pred) ** 2).sum()
    ss_tot = ((y_true - y_true.mean()) ** 2).sum()
    return 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")


# ---------------------------------------------------------------------------
# Figure 1 — Mutual Information
# ---------------------------------------------------------------------------

def fig1_mutual_information(feats: dict) -> None:
    from sklearn.feature_selection import mutual_info_regression
    from sklearn.decomposition import PCA

    y = feats["magnitude"]

    representations = [
        ("rgb",      "RGB feature\n(4096d → 50d PCA)", COLORS["rgb"]),
        ("gt_depth", "GT depth feat.\n(1024d → 50d PCA)", COLORS["depth_gt"]),
        ("model2",   "Model 2 pred.\n(1024d → 50d PCA)", COLORS["depth_pred"]),
        ("model4",   "Model 4 pred.\n(1024d → 50d PCA)", COLORS["depth_pred"]),
    ]

    print("[fig1] computing Mutual Information (KNN estimator)...")
    mis = []
    for key, label, color in representations:
        X = feats[key]
        # Reduce to 50d for MI estimator efficiency
        n_components = min(50, X.shape[1], X.shape[0] - 1)
        pca = PCA(n_components=n_components, random_state=42)
        X_red = pca.fit_transform(X)
        mi = mutual_info_regression(X_red, y, n_neighbors=5, random_state=42)
        total_mi = float(mi.sum())
        mis.append((label, color, total_mi))
        print(f"  {key}: MI={total_mi:.4f} bits (sum over {n_components} PCA dims)")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(mis))
    labels, colors, vals = zip(*mis)
    bars = ax.bar(x, vals, color=colors, zorder=3, width=0.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.002,
                f"{v:.4f}", ha="center", va="bottom", fontsize=10)

    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Mutual Information with magnitude\n(sum over PCA dims, KNN estimator)")
    ax.set_title("I(Feature; Translation Magnitude)\nHigher = more motion information in feature",
                 fontweight="bold")

    patches = [
        mpatches.Patch(color=COLORS["rgb"],        label="RGB feature"),
        mpatches.Patch(color=COLORS["depth_gt"],   label="GT depth feature"),
        mpatches.Patch(color=COLORS["depth_pred"], label="Predicted depth feature"),
    ]
    ax.legend(handles=patches, fontsize=9)
    fig.tight_layout()
    out = FIGURES_DIR / "fig1_mutual_information.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {out.name}")


# ---------------------------------------------------------------------------
# Figure 2 — Combined probe: R² of each feature vs combined (Ridge)
# ---------------------------------------------------------------------------

def fig2_combined_probe(feats: dict) -> None:
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler

    y = feats["magnitude"]
    train_idx, test_idx = _grouped_split(feats["video_id"])
    y_tr, y_te = y[train_idx], y[test_idx]
    print(f"[fig2] split: {len(train_idx)} train / {len(test_idx)} test")

    alphas = [1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100, 1000]

    def _probe(name, X):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X[train_idx])
        X_te = sc.transform(X[test_idx])
        model = RidgeCV(alphas=alphas, cv=3)
        model.fit(X_tr, y_tr)
        r2_tr = _r2(y_tr, model.predict(X_tr))
        r2_te = _r2(y_te, model.predict(X_te))
        print(f"  {name}: R²_train={r2_tr:.4f}  R²_test={r2_te:.4f}  α={model.alpha_:.4g}")
        return r2_tr, r2_te

    # Individual
    r2_rgb    = _probe("RGB alone",    feats["rgb"])
    r2_model4 = _probe("Model4 alone", feats["model4"])
    r2_gt     = _probe("GT depth alone", feats["gt_depth"])

    # Combined: RGB + Model4
    rgb_m4  = np.concatenate([feats["rgb"], feats["model4"]], axis=1)
    r2_comb = _probe("RGB + Model4", rgb_m4)

    # Combined: RGB + GT depth
    rgb_gt     = np.concatenate([feats["rgb"], feats["gt_depth"]], axis=1)
    r2_comb_gt = _probe("RGB + GT depth", rgb_gt)

    entries = [
        ("RGB\nalone",       COLORS["rgb"],        r2_rgb),
        ("GT depth\nalone",  COLORS["depth_gt"],   r2_gt),
        ("Model 4\nalone",   COLORS["depth_pred"], r2_model4),
        ("RGB +\nModel 4",   COLORS["combined"],   r2_comb),
        ("RGB +\nGT depth",  COLORS["combined"],   r2_comb_gt),
    ]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(entries))
    labels    = [e[0] for e in entries]
    colors    = [e[1] for e in entries]
    r2_trains = [e[2][0] for e in entries]
    r2_tests  = [e[2][1] for e in entries]

    ax.bar(x - 0.18, r2_trains, width=0.35, color=colors, alpha=0.5, label="Train", zorder=3)
    bars = ax.bar(x + 0.18, r2_tests,  width=0.35, color=colors, label="Test",  zorder=3)

    for bar, v in zip(bars, r2_tests):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.005,
                f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    # Synergy marker: does RGB+Model4 exceed sum?
    sum_r2 = r2_rgb[1] + r2_model4[1]
    ax.axhline(sum_r2, color=COLORS["combined"], linestyle=":", linewidth=1.5,
               label=f"RGB + Model4 (summed, {sum_r2:.3f})")

    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("R² (translation magnitude)")
    ax.set_title("Combined Probe — Synergy vs Redundancy\n"
                 "Dotted line = sum of individual R² (additive baseline)",
                 fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_ylim(-0.02, max(r2_trains + r2_tests) + 0.12)
    fig.tight_layout()
    out = FIGURES_DIR / "fig2_combined_probe.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {out.name}")


# ---------------------------------------------------------------------------
# Figure 3 — PCA variance explained (how compact is motion info?)
# ---------------------------------------------------------------------------

def fig3_pca_variance(feats: dict) -> None:
    from sklearn.decomposition import PCA

    y = feats["magnitude"]

    spaces = [
        ("model4",   "Model 4 predicted depth", COLORS["depth_pred"]),
        ("gt_depth", "GT depth feature",        COLORS["depth_gt"]),
        ("rgb",      "RGB feature",             COLORS["rgb"]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: cumulative variance explained by PCA
    ax = axes[0]
    for key, label, color in spaces:
        pca = PCA(n_components=min(100, feats[key].shape[1]), random_state=42)
        pca.fit(feats[key])
        cum_var = np.cumsum(pca.explained_variance_ratio_)
        ax.plot(np.arange(1, len(cum_var)+1), cum_var, color=color, label=label, linewidth=2)
    ax.axhline(0.9, color="gray", linestyle="--", linewidth=1, label="90% threshold")
    ax.set_xlabel("Number of PCA components")
    ax.set_ylabel("Cumulative variance explained")
    ax.set_title("Information Compactness\n(fewer components for 90% = more compact)", fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xlim(0, 100)

    # Right: R² per top-k PCA components
    ax = axes[1]
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    train_idx, test_idx = _grouped_split(feats["video_id"])
    ks = [1, 2, 5, 10, 20, 50, 100, 200, 512]

    for key, label, color in spaces:
        r2s = []
        for k in ks:
            k_actual = min(k, feats[key].shape[1])
            pca = PCA(n_components=k_actual, random_state=42)
            X_red = pca.fit_transform(feats[key])
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_red[train_idx])
            X_te = sc.transform(X_red[test_idx])
            m = Ridge(alpha=0.01).fit(X_tr, y[train_idx])
            r2s.append(_r2(y[test_idx], m.predict(X_te)))
        ax.plot(ks[:len(r2s)], r2s, "o-", color=color, label=label, linewidth=2)

    ax.set_xscale("log")
    ax.set_xlabel("Top-k PCA components used")
    ax.set_ylabel("R² (translation magnitude, test)")
    ax.set_title("R² vs PCA Dimensionality\n(how quickly does R² saturate?)", fontweight="bold")
    ax.legend(fontsize=9)

    fig.suptitle("Feature Space Compactness Analysis", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = FIGURES_DIR / "fig3_pca_compactness.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {out.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-samples", type=int, default=20000)
    ap.add_argument("--shards-dir", default=str(SHARDS_DIR))
    ap.add_argument("--skip-fig1", action="store_true", help="Skip MI computation (slow)")
    args = ap.parse_args()

    print(f"[03_information_theory] n_samples={args.n_samples}")
    feats = load_features(Path(args.shards_dir), args.n_samples)

    if not args.skip_fig1:
        fig1_mutual_information(feats)
    fig2_combined_probe(feats)
    fig3_pca_variance(feats)

    print(f"\n[done] figures saved to: {FIGURES_DIR}")
    for f in sorted(FIGURES_DIR.glob("*.png")):
        print(f"  {f.name}")

    print(f"\n[done] figures saved to: {FIGURES_DIR}")
    for f in sorted(FIGURES_DIR.glob("*.png")):
        print(f"  {f.name}")
