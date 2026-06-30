#!/usr/bin/env python3
"""t-SNE latent space visualization for Model 2, Model 4, and GT Depth.

Pipeline: PCA 1024d → 50d → t-SNE 2d (standard practice for speed + stability)

Figures:
  fig_tsne_magnitude  — 3 panels colored by translation magnitude
  fig_tsne_video      — 3 panels colored by video_id cluster
  fig_tsne_compare    — side-by-side Model 4 vs GT depth, both magnitude + density

Usage:
    python3 visualize_tsne.py [--n-samples 6000] [--perplexity 40]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize, BoundaryNorm
from matplotlib.gridspec import GridSpec

SCRIPT_DIR  = Path(__file__).resolve().parent
FIGURES_DIR = SCRIPT_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

SHARDS_DIR = Path("/data/minhdo/datasets/libero10_features/libero10_features")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "figure.dpi": 150,
})


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def load_features(shards_dir: Path, n_samples: int, seed: int = 42) -> dict:
    import torch
    files = sorted(shards_dir.glob("*.pt"))
    parts = [torch.load(f, map_location="cpu") for f in files]

    def _cat(key):
        return torch.cat([p[key] for p in parts if key in p], dim=0).numpy().astype(np.float32)

    all_feats = {
        "model2":    _cat("z_depth_feature_pred_model2"),
        "model4":    _cat("z_depth_feature_pred_model4"),
        "gt_depth":  _cat("z_depth_feature_gt"),
        "magnitude": _cat("magnitude"),
        "video_id":  [v for p in parts for v in p["video_id"]],
    }
    print(f"[load] total: {len(all_feats['magnitude'])} rows")

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(all_feats["magnitude"]), size=min(n_samples, len(all_feats["magnitude"])), replace=False)
    out = {k: (v[idx] if isinstance(v, np.ndarray) else [v[i] for i in idx])
           for k, v in all_feats.items()}
    print(f"[load] sampled: {len(out['magnitude'])} rows")
    return out


# ---------------------------------------------------------------------------
# PCA → t-SNE
# ---------------------------------------------------------------------------

def fit_tsne(X: np.ndarray, pca_dims: int = 50, perplexity: float = 40,
             n_iter: int = 1000) -> np.ndarray:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    print(f"    PCA {X.shape[1]}d → {pca_dims}d ...", end=" ", flush=True)
    X_sc = StandardScaler().fit_transform(X)
    X_pca = PCA(n_components=min(pca_dims, X.shape[1]), random_state=42).fit_transform(X_sc)
    print(f"t-SNE (perp={perplexity}) ...", end=" ", flush=True)
    import sklearn
    tsne_kwargs = dict(n_components=2, perplexity=perplexity, random_state=42)
    if tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 2):
        tsne_kwargs["max_iter"] = n_iter
    else:
        tsne_kwargs["n_iter"] = n_iter
    emb = TSNE(**tsne_kwargs).fit_transform(X_pca)
    print("done")
    return emb


# ---------------------------------------------------------------------------
# Figure 1 — 3 panels: Model2 | Model4 | GT depth — colored by magnitude
# ---------------------------------------------------------------------------

def fig_tsne_magnitude(feats: dict, embeddings: dict) -> None:
    spaces = [
        ("model2",   "Model 2 predicted depth (1024d)"),
        ("model4",   "Model 4 predicted depth (1024d)"),
        ("gt_depth", "GT depth feature (1024d)"),
    ]

    mag = feats["magnitude"]
    norm = Normalize(vmin=mag.min(), vmax=np.percentile(mag, 98))
    cmap = cm.plasma

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    for ax, (key, title) in zip(axes, spaces):
        emb = embeddings[key]
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=mag, cmap=cmap, norm=norm,
                        s=4, alpha=0.55, rasterized=True)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel("t-SNE 1", fontsize=9)
        ax.set_ylabel("t-SNE 2", fontsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)

    cbar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap),
                        ax=axes, orientation="vertical", fraction=0.013, pad=0.01)
    cbar.set_label("Translation magnitude (mm)", fontsize=10)

    fig.suptitle(
        "t-SNE of Latent Features — colored by Translation Magnitude\n"
        "Smooth color gradient = structured motion representation",
        fontsize=12, fontweight="bold", y=1.02
    )
    fig.tight_layout()
    out = FIGURES_DIR / "fig_tsne_magnitude.png"
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  [OK] {out.name}")


# ---------------------------------------------------------------------------
# Figure 2 — 3 panels colored by video_id (to show task clustering)
# ---------------------------------------------------------------------------

def fig_tsne_video(feats: dict, embeddings: dict) -> None:
    spaces = [
        ("model2",   "Model 2 predicted depth"),
        ("model4",   "Model 4 predicted depth"),
        ("gt_depth", "GT depth feature"),
    ]

    # Assign numeric ID per unique video
    unique_vids = sorted(set(feats["video_id"]))
    vid2int = {v: i for i, v in enumerate(unique_vids)}
    vid_ints = np.array([vid2int[v] for v in feats["video_id"]])
    n_vids = len(unique_vids)

    cmap = cm.get_cmap("tab20", min(n_vids, 20))

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    for ax, (key, title) in zip(axes, spaces):
        emb = embeddings[key]
        ax.scatter(emb[:, 0], emb[:, 1], c=vid_ints % 20, cmap=cmap,
                   s=4, alpha=0.45, rasterized=True)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel("t-SNE 1", fontsize=9)
        ax.set_ylabel("t-SNE 2", fontsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.suptitle(
        "t-SNE colored by video_id (task/demo group)\n"
        "Tight clusters = feature encodes task identity; mixed = motion-generalized",
        fontsize=12, fontweight="bold", y=1.02
    )
    fig.tight_layout()
    out = FIGURES_DIR / "fig_tsne_video_cluster.png"
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  [OK] {out.name}")


# ---------------------------------------------------------------------------
# Figure 3 — Model 4 vs GT depth: magnitude + density (2×2 grid)
# ---------------------------------------------------------------------------

def fig_tsne_compare(feats: dict, embeddings: dict) -> None:
    mag  = feats["magnitude"]
    norm = Normalize(vmin=mag.min(), vmax=np.percentile(mag, 98))
    cmap = cm.plasma

    fig = plt.figure(figsize=(13, 10))
    gs  = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.08)

    pairs = [
        ("model4",   "Model 4 predicted depth"),
        ("gt_depth", "GT depth feature"),
    ]

    for col, (key, title) in enumerate(pairs):
        emb = embeddings[key]

        # Row 0: colored by magnitude
        ax0 = fig.add_subplot(gs[0, col])
        ax0.scatter(emb[:, 0], emb[:, 1], c=mag, cmap=cmap, norm=norm,
                    s=5, alpha=0.55, rasterized=True)
        ax0.set_title(f"{title}\n(colored by magnitude)", fontsize=10, fontweight="bold")
        ax0.set_xticks([]); ax0.set_yticks([])
        for spine in ax0.spines.values(): spine.set_visible(False)

        # Row 1: 2D density hexbin
        ax1 = fig.add_subplot(gs[1, col])
        hb = ax1.hexbin(emb[:, 0], emb[:, 1], gridsize=50, cmap="YlOrRd",
                        mincnt=1, bins="log")
        fig.colorbar(hb, ax=ax1, label="log10(count)", fraction=0.04, pad=0.02)
        ax1.set_title(f"{title}\n(density)", fontsize=10, fontweight="bold")
        ax1.set_xticks([]); ax1.set_yticks([])
        for spine in ax1.spines.values(): spine.set_visible(False)

    # Shared magnitude colorbar for row 0
    cbar_ax = fig.add_axes([0.92, 0.55, 0.015, 0.35])
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cbar_ax,
                 label="Translation magnitude (mm)")

    fig.suptitle("t-SNE Deep Comparison: Model 4 vs GT Depth\n"
                 "Top: motion gradient | Bottom: embedding density",
                 fontsize=12, fontweight="bold")
    out = FIGURES_DIR / "fig_tsne_compare_model4_vs_gt.png"
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  [OK] {out.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-samples",  type=int,   default=6000)
    ap.add_argument("--perplexity", type=float, default=40)
    ap.add_argument("--pca-dims",   type=int,   default=50)
    ap.add_argument("--n-iter",     type=int,   default=1000)
    ap.add_argument("--shards-dir", default=str(SHARDS_DIR))
    args = ap.parse_args()

    print(f"[t-SNE] n_samples={args.n_samples}  perplexity={args.perplexity}  pca_dims={args.pca_dims}")
    feats = load_features(Path(args.shards_dir), args.n_samples)

    print("[t-SNE] Fitting embeddings (PCA→t-SNE for each space)...")
    embeddings = {}
    for key in ("model2", "model4", "gt_depth"):
        print(f"  {key}:", end="")
        embeddings[key] = fit_tsne(feats[key], pca_dims=args.pca_dims,
                                   perplexity=args.perplexity, n_iter=args.n_iter)

    print("[t-SNE] Generating figures...")
    fig_tsne_magnitude(feats, embeddings)
    fig_tsne_video(feats, embeddings)
    fig_tsne_compare(feats, embeddings)

    print(f"\n[done] figures → {FIGURES_DIR}")
    for f in sorted(FIGURES_DIR.glob("fig_tsne*.png")):
        print(f"  {f.name}")
