# -*- coding: utf-8 -*-
"""
Unsupervised Clustering on Pretrained VAE Latent Space (K = 4: K-Means vs. GMM).
Loads the trained VAE weights (no retraining) and evaluates pure unsupervised
clustering (Raw 64D vs. PCA 95% + L2) against the 4 tumor classes.
"""

import argparse
import os
import sys

os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

_here = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = _here if os.path.exists(os.path.join(_here, "model_utils.py")) else os.path.dirname(_here)
sys.path[:0] = [
    os.path.join(PROJECT_ROOT, d)
    for d in ("01_data_exploration_preprocessing", "03_unsupervised_learning", "utils")
]
os.chdir(PROJECT_ROOT)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    adjusted_rand_score,
    confusion_matrix,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize

from data_exploration import SEED, classes, section, show, testing_folder_path
from model_utils import show_and_save
from preprocessing import image_size, normalize_and_encode, preprocess_dataset
from vae import VAE, build_decoder, build_encoder


def align_clusters(y_true, y_pred, n_classes):
    """Map unsupervised cluster IDs to true class IDs via Hungarian matching for evaluation."""
    cm = confusion_matrix(y_true, y_pred, labels=range(n_classes))
    row_ind, col_ind = linear_sum_assignment(-cm)
    mapping = {int(col): int(row) for row, col in zip(row_ind, col_ind)}
    aligned = np.array([mapping[c] for c in y_pred])
    acc = float(np.mean(aligned == y_true))
    return aligned, acc, confusion_matrix(y_true, aligned, labels=range(n_classes))


def plot_cluster_heatmaps(matrices, class_names, save_path):
    """Side-by-side contingency heatmaps (True Class vs. Aligned Cluster) for K-Means and GMM."""
    fig, axes = plt.subplots(1, len(matrices), figsize=(7 * len(matrices), 5.5))
    for ax, (name, cm, acc) in zip(np.atleast_1d(axes), matrices):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=[f"C{i}\n({c})" for i, c in enumerate(class_names)],
                    yticklabels=class_names)
        ax.set_title(f"{name} (Cluster Acc: {acc:.2%})", fontsize=12, fontweight="bold")
        ax.set_xlabel("Aligned Cluster")
        ax.set_ylabel("True Tumor Class")
        plt.setp(ax.get_yticklabels(), rotation=0)

    fig.suptitle("VAE Latent Space Clustering vs. True Tumor Classes (K = 4, PCA 95% + L2)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    show_and_save(save_path)


def plot_clustering_tsne(z_tsne, y_true, cluster_preds, class_names, save_path):
    """Compare True Classes vs. K-Means vs. GMM on the same 2D t-SNE projection."""
    colors = ["#E76F51", "#2A9D8F", "#264653", "#E9C46A"]
    panels = [("True Tumor Classes", y_true)] + list(cluster_preds.items())
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 5.5))

    for ax, (title, labels) in zip(axes, panels):
        for i, c_name in enumerate(class_names):
            mask = labels == i
            lbl = c_name if title == "True Tumor Classes" else f"Cluster {i} ({c_name})"
            ax.scatter(z_tsne[mask, 0], z_tsne[mask, 1], label=lbl,
                       color=colors[i % len(colors)], alpha=0.65, edgecolors="none", s=20)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle("Unsupervised Clustering on VAE Latent Space (K = 4, t-SNE)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    show_and_save(save_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run K=4 K-Means and GMM clustering on pretrained VAE embeddings.")
    parser.add_argument("--run", type=str, default="vae", help="Subfolder inside results/ (default: vae)")
    parser.add_argument("--latent-dim", type=int, default=64, help="Latent dim of the trained VAE (default: 64)")
    parser.add_argument("--pca-var", type=float, default=0.95, help="Variance ratio for PCA in (0, 1) (default: 0.95)")
    args, _ = parser.parse_known_args()

    results_dir = os.path.join(_here, "results", args.run)
    weights_path = os.path.join(results_dir, "vae_weights.weights.h5")
    if not os.path.exists(weights_path):
        sys.exit(f"[ERROR] Weights not found at '{weights_path}'. Run vae.py first.")

    section(f"Step 1: Load Test Set & Pretrained VAE ({args.run})")
    test_images, test_labels = preprocess_dataset(testing_folder_path)
    x_test, _ = normalize_and_encode(test_images, test_labels)

    encoder = build_encoder(input_shape=(*image_size, 3), latent_dim=args.latent_dim)
    decoder = build_decoder(latent_dim=args.latent_dim)
    vae = VAE(encoder, decoder, beta=1.0)
    _ = vae(x_test[:2])
    vae.load_weights(weights_path)

    z_raw, _, _ = encoder.predict(x_test, batch_size=32, verbose=0)

    # PCA directly on z_raw (no StandardScaler, which amplifies collapsed/noise VAE dims) -> L2 normalize
    z_pca_l2 = normalize(PCA(n_components=args.pca_var, random_state=SEED).fit_transform(z_raw), norm="l2")
    print(f"Raw latent shape: {z_raw.shape} -> PCA({args.pca_var:.0%} var) + L2 shape: {z_pca_l2.shape}")

    section("Step 2: Unsupervised Clustering at K=4 (Raw vs. PCA+L2)")
    n_classes = len(classes)
    feature_sets = {
        f"Raw ({z_raw.shape[1]}D)": z_raw,
        f"PCA({args.pca_var:.0%}) + L2 ({z_pca_l2.shape[1]}D)": z_pca_l2,
    }

    records, best_matrices, best_aligned = [], [], {}
    for feat_name, z_feat in feature_sets.items():
        clusterers = {
            "K-Means": KMeans(n_clusters=n_classes, random_state=SEED, n_init=20),
            "GMM (full)": GaussianMixture(n_components=n_classes, covariance_type="full", random_state=SEED, n_init=5),
            "GMM (diag)": GaussianMixture(n_components=n_classes, covariance_type="diag", random_state=SEED, n_init=5),
        }
        for name, model in clusterers.items():
            raw_pred = model.fit_predict(z_feat)
            aligned, acc, cm = align_clusters(test_labels, raw_pred, n_classes)

            records.append({
                "Representation": feat_name,
                "Clustering Method": name,
                "Silhouette Score": round(float(silhouette_score(z_feat, raw_pred)), 4),
                "ARI": round(float(adjusted_rand_score(test_labels, raw_pred)), 4),
                "NMI": round(float(normalized_mutual_info_score(test_labels, raw_pred)), 4),
                "Clustering Accuracy": round(acc, 4),
            })

            if feat_name.startswith("PCA") and name in ("K-Means", "GMM (full)"):
                best_matrices.append((name, cm, acc))
                best_aligned[f"{name} Clusters"] = aligned

    df = pd.DataFrame(records)
    show("Clustering Comparison on VAE Latent Space (K=4)", df)
    csv_path = os.path.join(results_dir, "vae_clustering_comparison.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved clustering metrics to: {csv_path}")

    section("Step 3: Save Clustering Visualizations")
    plot_cluster_heatmaps(best_matrices, classes, save_path=os.path.join(results_dir, "vae_clustering_heatmaps.png"))

    z_tsne = TSNE(n_components=2, perplexity=30, random_state=SEED, max_iter=1000).fit_transform(z_pca_l2)
    plot_clustering_tsne(z_tsne, test_labels, best_aligned, classes,
                         save_path=os.path.join(results_dir, "vae_clustering_tsne.png"))
