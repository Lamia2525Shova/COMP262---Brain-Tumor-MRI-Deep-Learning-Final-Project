# -*- coding: utf-8 -*-
"""
Created on Wed Nov 18 2026

@author: Daniel Augusto Ramirez Duenas
Unsupervised Learning: Variational Autoencoder (VAE) for Brain Tumor MRI.
This script builds, trains, and evaluates a Convolutional Variational Autoencoder (CVAE).
It performs:
  1. Unsupervised feature learning without class labels (X -> X).
  2. Latent space exploration and dimensionality reduction.
  3. Quality evaluation (Reconstruction Loss, MSE, PSNR).
  4. Latent space visualization (t-SNE / PCA) colored by real tumor classes.
  5. Unsupervised clustering evaluation (Silhouette Score, Adjusted Rand Index).
  6. Synthetic MRI generation by sampling from the latent prior N(0, I).
  7. Latent space interpolation between normal and tumor brain scans.
"""

import argparse
import os
import sys

os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Project setup: find project root and import shared modules
_here = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = _here if os.path.exists(os.path.join(_here, "model_utils.py")) else os.path.dirname(_here)
sys.path[:0] = [os.path.join(PROJECT_ROOT, d) for d in ("01_data_exploration_preprocessing", "utils")]
os.chdir(PROJECT_ROOT)

import keras
from keras import layers, ops
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import train_test_split

from data_exploration import SEED, classes, section, show, testing_folder_path, training_folder_path
from model_utils import free_gpu_memory, show_and_save
from preprocessing import image_size, normalize_and_encode, preprocess_dataset

# ============================================================
# Configuration
# ============================================================
batch_size  = 32
no_epochs   = 40
patience    = 7
latent_dim  = 64       # Dimension of the latent bottleneck space (z)
beta        = 1.0      # Weight for KL divergence (Beta-VAE)
learning_rate = 1e-3

results_dir = os.path.join(_here, "results", "vae")
os.makedirs(results_dir, exist_ok=True)

keras.utils.set_random_seed(SEED)
np.random.seed(SEED)


# ============================================================
# VAE Components: Sampling Layer
# ============================================================
@keras.saving.register_keras_serializable(package="vae")
class Sampling(layers.Layer):
    """Reparameterization trick: samples z = z_mean + exp(0.5 * z_log_var) * epsilon."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = ops.shape(z_mean)[0]
        dim = ops.shape(z_mean)[1]
        epsilon = keras.random.normal(shape=(batch, dim))
        return z_mean + ops.exp(0.5 * z_log_var) * epsilon


# ============================================================
# Encoder & Decoder Architecture
# ============================================================
def build_encoder(input_shape=(128, 128, 3), latent_dim=64):
    """Convolutional Encoder: compresses 128x128x3 image into z_mean and z_log_var."""
    encoder_inputs = layers.Input(shape=input_shape, name="encoder_input")

    x = layers.Conv2D(32, kernel_size=3, strides=2, padding="same", activation="relu")(encoder_inputs)
    x = layers.BatchNormalization()(x)

    x = layers.Conv2D(64, kernel_size=3, strides=2, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)

    x = layers.Conv2D(128, kernel_size=3, strides=2, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)

    x = layers.Conv2D(256, kernel_size=3, strides=2, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)

    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)

    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
    z = Sampling(name="z_sampled")([z_mean, z_log_var])

    return keras.Model(encoder_inputs, [z_mean, z_log_var, z], name="vae_encoder")


def build_decoder(latent_dim=64):
    """Convolutional Decoder: reconstructs 128x128x3 image from latent vector z."""
    latent_inputs = layers.Input(shape=(latent_dim,), name="decoder_input")

    x = layers.Dense(8 * 8 * 256, activation="relu")(latent_inputs)
    x = layers.Reshape((8, 8, 256))(x)

    x = layers.Conv2DTranspose(128, kernel_size=3, strides=2, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)

    x = layers.Conv2DTranspose(64, kernel_size=3, strides=2, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)

    x = layers.Conv2DTranspose(32, kernel_size=3, strides=2, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)

    decoder_outputs = layers.Conv2DTranspose(3, kernel_size=3, strides=2, padding="same", activation="sigmoid", name="reconstruction")(x)

    return keras.Model(latent_inputs, decoder_outputs, name="vae_decoder")


# ============================================================
# VAE Model with Custom Training & Loss
# ============================================================
class VAE(keras.Model):
    """Variational Autoencoder with ELBO loss (Reconstruction Loss + Beta * KL Divergence)."""

    def __init__(self, encoder, decoder, beta=1.0, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.beta = beta

        self.total_loss_tracker = keras.metrics.Mean(name="loss")
        self.recon_loss_tracker = keras.metrics.Mean(name="recon_loss")
        self.kl_loss_tracker    = keras.metrics.Mean(name="kl_loss")

    @property
    def metrics(self):
        return [self.total_loss_tracker, self.recon_loss_tracker, self.kl_loss_tracker]

    def call(self, inputs, training=False):
        z_mean, z_log_var, z = self.encoder(inputs, training=training)
        self._last_latent = (z_mean, z_log_var)
        return self.decoder(z, training=training)

    def compute_loss(self, x=None, y=None, y_pred=None, sample_weight=None):
        # Reuse the single forward pass from call() to avoid duplicating activations on GPU
        z_mean, z_log_var = self._last_latent
        self._last_latent = None
        reconstruction = y_pred

        # Pixel-level Mean Squared Error, scaled to total image elements
        num_pixels = 128 * 128 * 3
        recon_loss = ops.mean(ops.square(x - reconstruction)) * num_pixels

        # Kullback-Leibler (KL) Divergence: D_KL( q(z|x) || p(z) ) where p(z) ~ N(0, I)
        kl_loss = -0.5 * ops.mean(ops.sum(1.0 + z_log_var - ops.square(z_mean) - ops.exp(z_log_var), axis=1))

        total_loss = recon_loss + self.beta * kl_loss

        # Detach from autograd graph before metric tracking to prevent GPU memory leaks
        self.total_loss_tracker.update_state(ops.stop_gradient(total_loss))
        self.recon_loss_tracker.update_state(ops.stop_gradient(recon_loss))
        self.kl_loss_tracker.update_state(ops.stop_gradient(kl_loss))
        return total_loss


# ============================================================
# Visualization and Evaluation Functions
# ============================================================
def plot_vae_loss_curves(history, save_path=None):
    """Plot total loss, reconstruction loss, and KL divergence across epochs."""
    epochs = range(1, len(history.history["loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    metrics = [
        ("loss", "Total Loss (ELBO)", "#264653"),
        ("recon_loss", "Reconstruction Loss (MSE)", "#E76F51"),
        ("kl_loss", "KL Divergence", "#2A9D8F"),
    ]

    for ax, (key, title, color) in zip(axes, metrics):
        if key in history.history:
            ax.plot(epochs, history.history[key], "o-", color=color, label=f"Train {key}")
            if f"val_{key}" in history.history:
                ax.plot(epochs, history.history[f"val_{key}"], "s--", color=color, alpha=0.6, label=f"Val {key}")
            ax.set_title(title, fontsize=12, fontweight="bold")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.grid(alpha=0.3)
            ax.legend()

    fig.suptitle("VAE Training and Validation Loss Trajectories", fontsize=15, fontweight="bold")
    plt.tight_layout()
    show_and_save(save_path)


def plot_reconstructions(original, reconstructed, labels, class_names, num_samples=8, save_path=None):
    """Display original MRI images alongside their VAE reconstructions."""
    indices = np.linspace(0, len(original) - 1, num_samples).astype(int)
    fig, axes = plt.subplots(2, num_samples, figsize=(num_samples * 2.5, 5))

    for i, idx in enumerate(indices):
        lbl = class_names[labels[idx]] if labels is not None else ""

        # Original image
        axes[0, i].imshow(original[idx])
        axes[0, i].set_title(f"Original\n({lbl})", fontsize=9)
        axes[0, i].axis("off")

        # Reconstructed image
        axes[1, i].imshow(reconstructed[idx])
        axes[1, i].set_title("Reconstructed", fontsize=9)
        axes[1, i].axis("off")

    axes[0, 0].set_ylabel("Input MRI", fontsize=11, fontweight="bold")
    axes[1, 0].set_ylabel("VAE Output", fontsize=11, fontweight="bold")
    fig.suptitle("Original vs VAE Reconstructed Brain MRI", fontsize=14, fontweight="bold")
    plt.tight_layout()
    show_and_save(save_path)


def plot_latent_space_projection(z_embeddings, labels, class_names, save_path=None):
    """Project latent embeddings to 2D using t-SNE and PCA, colored by ground truth tumor classes."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 1. PCA Projection
    pca = PCA(n_components=2, random_state=SEED)
    z_pca = pca.fit_transform(z_embeddings)
    var_exp = pca.explained_variance_ratio_.sum() * 100

    colors = ["#E76F51", "#2A9D8F", "#264653", "#E9C46A"]
    for i, c_name in enumerate(class_names):
        mask = labels == i
        axes[0].scatter(z_pca[mask, 0], z_pca[mask, 1], label=c_name, color=colors[i % len(colors)], alpha=0.6, edgecolors="none", s=25)
    axes[0].set_title(f"PCA of Latent Space (Var: {var_exp:.1f}%)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("PC 1")
    axes[0].set_ylabel("PC 2")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # 2. t-SNE Projection
    tsne = TSNE(n_components=2, perplexity=30, random_state=SEED, max_iter=1000)
    z_tsne = tsne.fit_transform(z_embeddings)

    for i, c_name in enumerate(class_names):
        mask = labels == i
        axes[1].scatter(z_tsne[mask, 0], z_tsne[mask, 1], label=c_name, color=colors[i % len(colors)], alpha=0.6, edgecolors="none", s=25)
    axes[1].set_title("t-SNE of Latent Space", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("t-SNE 1")
    axes[1].set_ylabel("t-SNE 2")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle("Unsupervised Latent Space Structure (Colored by True Class)", fontsize=15, fontweight="bold")
    plt.tight_layout()
    show_and_save(save_path)


def generate_synthetic_samples(decoder, latent_dim=64, num_samples=16, save_path=None):
    """Sample random vectors z ~ N(0, I) from the latent prior and decode them into synthetic MRI scans."""
    z_random = np.random.normal(size=(num_samples, latent_dim)).astype("float32")
    generated_images = decoder.predict(z_random, verbose=0)

    cols = 4
    rows = (num_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.5))

    for i, ax in enumerate(np.ravel(axes)):
        ax.axis("off")
        if i < num_samples:
            ax.imshow(generated_images[i])
            ax.set_title(f"Sample {i+1}", fontsize=9)

    fig.suptitle("Synthetic Brain MRI Generated by VAE Prior Sampling: z ~ N(0, I)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    show_and_save(save_path)


def plot_latent_interpolation(encoder, decoder, img1, img2, label1_name, label2_name, steps=10, save_path=None):
    """Interpolate linearly between two MRI scans in the latent space: z(alpha) = (1-a)*z1 + a*z2."""
    z_mean1, _, _ = encoder.predict(np.expand_dims(img1, 0), verbose=0)
    z_mean2, _, _ = encoder.predict(np.expand_dims(img2, 0), verbose=0)

    alphas = np.linspace(0, 1, steps)
    interpolated_z = np.array([(1 - a) * z_mean1[0] + a * z_mean2[0] for a in alphas])
    interpolated_images = decoder.predict(interpolated_z, verbose=0)

    fig, axes = plt.subplots(1, steps, figsize=(steps * 2.2, 2.8))
    for i, ax in enumerate(axes):
        ax.imshow(interpolated_images[i])
        ax.axis("off")
        ax.set_title(f"{alphas[i]:.1f}", fontsize=9)

    axes[0].set_ylabel(label1_name, fontsize=10, fontweight="bold")
    axes[-1].set_ylabel(label2_name, fontsize=10, fontweight="bold")
    fig.suptitle(f"Latent Interpolation: {label1_name} -> {label2_name}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    show_and_save(save_path)


# ============================================================
# Main Execution Pipeline
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate Brain MRI VAE.")
    parser.add_argument("--beta", type=float, default=beta, help="Weight for KL divergence (default: 1.0)")
    parser.add_argument("--latent-dim", type=int, default=latent_dim, help="Latent bottleneck dim (default: 64)")
    parser.add_argument("--epochs", type=int, default=no_epochs, help="Max training epochs (default: 40)")
    args, _ = parser.parse_known_args()

    beta = args.beta
    latent_dim = args.latent_dim
    no_epochs = args.epochs
    run_tag = f"vae_b{beta}_z{latent_dim}" if (beta != 1.0 or latent_dim != 64) else "vae"
    results_dir = os.path.join(_here, "results", run_tag)
    os.makedirs(results_dir, exist_ok=True)

    # ------------------------------------------------------------
    # Step 1: Load and Preprocess Data
    # ------------------------------------------------------------
    section(f"Step 1: Load and Preprocess the Dataset (Run: {run_tag})")

    if not os.path.exists(training_folder_path) or not os.path.exists(testing_folder_path):
        sys.exit(f"[ERROR] Dataset folders not found. Please check '{training_folder_path}' and '{testing_folder_path}'.")

    train_images, train_labels_raw = preprocess_dataset(training_folder_path)
    test_images,  test_labels_raw  = preprocess_dataset(testing_folder_path)

    # Normalize to [0, 1] range
    x_train_full, _ = normalize_and_encode(train_images, train_labels_raw)
    x_test,       _ = normalize_and_encode(test_images,  test_labels_raw)

    # Split train into train and validation sets
    x_train, x_val, train_y_raw, val_y_raw = train_test_split(
        x_train_full, train_labels_raw, test_size=0.20, stratify=train_labels_raw, random_state=SEED
    )

    show("Dataset splits for VAE", pd.DataFrame({
        "Images": [len(x_train), len(x_val), len(x_test)],
        "Shape": [x_train.shape[1:], x_val.shape[1:], x_test.shape[1:]]},
        index=["Training", "Validation", "Testing"]))

    # ------------------------------------------------------------
    # Step 2: Build VAE Architecture
    # ------------------------------------------------------------
    section("Step 2: Build Convolutional Variational Autoencoder (CVAE)")

    input_shape = (*image_size, 3)
    encoder = build_encoder(input_shape=input_shape, latent_dim=latent_dim)
    decoder = build_decoder(latent_dim=latent_dim)

    vae = VAE(encoder, decoder, beta=beta, name="Brain_MRI_VAE")
    vae.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate))

    print("\n--- Encoder Summary ---")
    encoder.summary()
    print("\n--- Decoder Summary ---")
    decoder.summary()

    # ------------------------------------------------------------
    # Step 3: Train VAE with Early Stopping and Checkpointing
    # ------------------------------------------------------------
    section("Step 3: Train Variational Autoencoder")

    checkpoint_path = os.path.join(results_dir, "vae_weights.weights.h5")
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1),
        keras.callbacks.ModelCheckpoint(checkpoint_path, monitor="val_loss", save_best_only=True, save_weights_only=True)
    ]

    history = vae.fit(
        x_train, x_train,
        validation_data=(x_val, x_val),
        epochs=no_epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=2
    )

    # ------------------------------------------------------------
    # Step 4: Evaluate Reconstruction on Test Set
    # ------------------------------------------------------------
    section("Step 4: Evaluate Reconstruction Performance on Test Set")

    reconstructed_test = vae.predict(x_test, batch_size=batch_size, verbose=0)

    # Compute Reconstruction Metrics
    test_mse  = float(np.mean((x_test - reconstructed_test) ** 2))
    test_psnr = float(10.0 * np.log10(1.0 / test_mse)) if test_mse > 0 else float("inf")

    print(f"\nTest Reconstruction Metrics:")
    print(f"  * Mean Squared Error (MSE) : {test_mse:.6f}")
    print(f"  * Peak Signal-to-Noise Ratio: {test_psnr:.2f} dB")

    # ------------------------------------------------------------
    # Step 5: Unsupervised Representation & Clustering Quality
    # ------------------------------------------------------------
    section("Step 5: Latent Space Clustering & Feature Quality")

    z_mean_test, _, _ = encoder.predict(x_test, batch_size=batch_size, verbose=0)

    # Unsupervised K-Means clustering in the latent space (k=4 corresponding to tumor categories)
    kmeans = KMeans(n_clusters=len(classes), random_state=SEED, n_init=10)
    cluster_predictions = kmeans.fit_predict(z_mean_test)

    sil_score = float(silhouette_score(z_mean_test, cluster_predictions))
    ari_score = float(adjusted_rand_score(test_labels_raw, cluster_predictions))

    print(f"Latent Space Unsupervised Clustering (k={len(classes)}):")
    print(f"  * Silhouette Score          : {sil_score:.4f} (cluster cohesion and separation)")
    print(f"  * Adjusted Rand Index (ARI) : {ari_score:.4f} (agreement with true tumor classes)")

    # Save summary metrics to CSV for direct comparison with teammate's model
    summary_df = pd.DataFrame([{
        "Model": "Variational Autoencoder (VAE)",
        "Latent Dim": latent_dim,
        "Beta": beta,
        "Test MSE": round(test_mse, 6),
        "Test PSNR (dB)": round(test_psnr, 2),
        "Latent Silhouette Score": round(sil_score, 4),
        "Latent ARI vs Classes": round(ari_score, 4),
    }])
    metrics_path = os.path.join(results_dir, "vae_evaluation_summary.csv")
    summary_df.to_csv(metrics_path, index=False)
    print(f"\nMetrics summary saved to: {metrics_path}")

    # ponytail: append to shared sweep ledger for fast A/B comparison across runs
    sweep_path = os.path.join(_here, "results", "vae_hyperparameter_sweep.csv")
    if os.path.exists(sweep_path):
        pd.concat([pd.read_csv(sweep_path), summary_df]).drop_duplicates(subset=["Latent Dim", "Beta"], keep="last").to_csv(sweep_path, index=False)
    else:
        summary_df.to_csv(sweep_path, index=False)

    # ------------------------------------------------------------
    # Step 6: Generate Visualizations & Qualitative Plots
    # ------------------------------------------------------------
    section("Step 6: Generate Visualizations and Visual Progress Artifacts")

    # 1. Training & Validation loss curves
    plot_vae_loss_curves(history, save_path=os.path.join(results_dir, "vae_train_val_loss.png"))

    # 2. Side-by-side original vs reconstructed test images
    plot_reconstructions(
        x_test, reconstructed_test, test_labels_raw, classes,
        num_samples=8, save_path=os.path.join(results_dir, "vae_reconstructions.png")
    )

    # 3. 2D Latent space projections (PCA & t-SNE)
    plot_latent_space_projection(
        z_mean_test, test_labels_raw, classes,
        save_path=os.path.join(results_dir, "vae_latent_space_tsne.png")
    )

    # 4. Generative sampling of synthetic brain MRIs
    generate_synthetic_samples(
        decoder, latent_dim=latent_dim, num_samples=16,
        save_path=os.path.join(results_dir, "vae_generated_samples.png")
    )

    # 5. Latent space interpolation between two contrasting test cases
    # Pick a 'notumor' image and a 'glioma' image if available
    try:
        idx_notumor = np.where(test_labels_raw == classes.index("notumor"))[0][0]
        idx_glioma  = np.where(test_labels_raw == classes.index("glioma"))[0][0]
        plot_latent_interpolation(
            encoder, decoder, x_test[idx_notumor], x_test[idx_glioma],
            label1_name="No Tumor", label2_name="Glioma", steps=10,
            save_path=os.path.join(results_dir, "vae_latent_interpolation.png")
        )
    except Exception as e:
        print(f"Skipping interpolation plot: {e}")

    print("\n" + "=" * 70)
    print(" VAE Execution Complete! All artifacts saved to:", results_dir)
    print("=" * 70)
