#!/usr/bin/env python3
"""Phase 1 — Latent Space Analysis via UMAP.

Loads feature vectors from LIBERO-10 shards, runs UMAP, and visualizes:
  fig1 — UMAP colored by translation magnitude (Model 4 vs GT depth vs RGB)
  fig2 — UMAP colored by video_id cluster (topology check)
  fig3 — Gradient smoothness score: how well UMAP preserves magnitude ordering

Usage:
    python3 visualize.py [--n-samples 10000] [--shards-dir PATH]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize

SCRIPT_DIR  = Path(__file__).resolve().parent
FIGURES_DIR = SCRIPT_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

SHARDS_DIR = Path("/data/minhdo/datasets/libero10_features/libero10_features")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150,
})


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_features(shards_dir: Path, n_samples: int, seed: int = 42) -> dict:
    """Load and subsample feature vectors from all .pt shards."""
    import torch
    files = sorted(shards_dir.glob("*.pt"))
    if not files:
        raise FileNotFoundError(f"No .pt shards in {shards_dir}")

    parts = [torch.load(f, map_location="cpu") for f in files]

    def _cat(key):
        tensors = [p[key] for p in parts if key in p]
        return torch.cat(tensors, dim=0).numpy().astype(np.float32)

    feats = {
        "model4":    _cat("z_depth_feature_pred_model4"),
        "model2":    _cat("z_depth_feature_pred_model2"),
        "gt_depth":  _cat("z_depth_feature_gt"),
        "rgb":       _cat("z_rgb_feature_input"),
        "magnitude": _cat("magnitude"),
        "video_id":  [v for p in parts for v in p["video_id"]],
    }
    print(f"[load] total rows: {len(feats['magnitude'])}")

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(feats["magnitude"]), size=min(n_samples, len(feats["magnitude"])), replace=False)
    return {k: v[idx] if isinstance(v, np.ndarray) else [v[i] for i in idx]
            for k, v in feats.items()}


# ---------------------------------------------------------------------------
# UMAP fitting
# ---------------------------------------------------------------------------

def fit_umap(X: np.ndarray, n_neighbors: int = 15, min_dist: float = 0.1) -> np.ndarray:
    import umap as umap_lib
    reducer = umap_lib.UMAP(n_neighbors=n_neighbors, min_dist=min_dist,
                            n_components=2, random_state=42, verbose=False)
    return reducer.fit_transform(X)


# ---------------------------------------------------------------------------
# Figure 1 — UMAP colored by translation magnitude (3 features side-by-side)
# ---------------------------------------------------------------------------

def fig1_umap_magnitude(feats: dict) -> None:
    print("[fig1] fitting UMAPs...")
    spaces = [
        ("model4",   "Model 4 predicted depth (1024d)", "#2a9d8f"),
        ("gt_depth", "GT depth feature (1024d)",        "#f4a261"),
        ("rgb",      "RGB feature input (4096d)",       "#7bafd4"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    norm = Normalize(vmin=feats["magnitude"].min(), vmax=feats["magnitude"].max())
    cmap = cm.plasma

    for ax, (key, title, _) in zip(axes, spaces):
        print(f"  UMAP {key}...", end=" ", flush=True)
        emb = fit_umap(feats[key])
        print("done")

        sc = ax.scatter(emb[:, 0], emb[:, 1], c=feats["magnitude"],
                        cmap=cmap, norm=norm, s=3, alpha=0.6, rasterized=True)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2")

    cbar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap),
                        ax=axes, orientation="vertical", fraction=0.015, pad=0.02)
    cbar.set_label("Translation magnitude (mm)")
    fig.suptitle("UMAP colored by translation magnitude\n"
                 "Smooth gradient = structured motion representation",
                 fontsize=12, fontweight="bold")
    out = FIGURES_DIR / "fig1_umap_magnitude.png"
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  [OK] {out.name}")


# ---------------------------------------------------------------------------
# Figure 2 — Gradient smoothness score (quantitative)
# ---------------------------------------------------------------------------

def fig2_gradient_smoothness(feats: dict) -> None:
    """For each feature space, measure how smoothly magnitude varies in UMAP space.

    Method: For each point, compute correlation between distance-to-neighbors in
    UMAP space and difference in magnitude. Higher = smoother gradient = better
    motion structure preserved.
    """
    from sklearn.neighbors import NearestNeighbors
    print("[fig2] computing gradient smoothness...")

    spaces = [
        ("model4",   "Model 4\npred. depth", "#2a9d8f"),
        ("model2",   "Model 2\npred. depth", "#1a7a6f"),
        ("gt_depth", "GT depth\nfeature",    "#f4a261"),
        ("rgb",      "RGB\nfeature input",   "#7bafd4"),
    ]

    scores = []
    for key, label, color in spaces:
        print(f"  UMAP {key}...", end=" ", flush=True)
        emb = fit_umap(feats[key])
        print("done", end=" | ", flush=True)

        # KNN in UMAP space → correlation with magnitude difference
        nbrs = NearestNeighbors(n_neighbors=20).fit(emb)
        dists, idxs = nbrs.kneighbors(emb)

        mag = feats["magnitude"]
        corrs = []
        for i in range(len(mag)):
            nn_mag_diff = np.abs(mag[idxs[i]] - mag[i])
            nn_dist     = dists[i]
            if nn_dist.std() > 0 and nn_mag_diff.std() > 0:
                corrs.append(np.corrcoef(nn_dist, nn_mag_diff)[0, 1])
        score = float(np.nanmean(corrs))
        scores.append((label, color, score))
        print(f"smoothness={score:.4f}")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels, colors, vals = zip(*scores)
    x = np.arange(len(vals))
    bars = ax.bar(x, vals, color=colors, zorder=3)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.003,
                f"{v:.4f}", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Mean KNN-distance / magnitude-diff correlation\n(higher = smoother gradient)")
    ax.set_title("Gradient Smoothness in UMAP Space\n"
                 "Measures how well feature space preserves motion ordering",
                 fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top","right"]].set_visible(False)

    out = FIGURES_DIR / "fig2_gradient_smoothness.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {out.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-samples", type=int, default=8000,
                    help="Number of frames to subsample (default 8000)")
    ap.add_argument("--shards-dir", default=str(SHARDS_DIR))
    ap.add_argument("--skip-smoothness", action="store_true",
                    help="Skip fig2 (slower, runs 4 UMAPs)")
    args = ap.parse_args()

    print(f"[02_latent_space_umap] n_samples={args.n_samples}")
    feats = load_features(Path(args.shards_dir), args.n_samples)

    fig1_umap_magnitude(feats)
    if not args.skip_smoothness:
        fig2_gradient_smoothness(feats)

    print(f"\n[done] figures saved to: {FIGURES_DIR}")
    for f in sorted(FIGURES_DIR.glob("*.png")):
        print(f"  {f.name}")
