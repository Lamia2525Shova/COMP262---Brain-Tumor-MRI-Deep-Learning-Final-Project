# -*- coding: utf-8 -*-
"""
Created on Wed Nov 18 2026

@author: Chitra Savaj
Unsupervised Learning: Convolutional Autoencoder (CAE) + Gaussian Mixture Model (GMM)
Implements:
  1. Unsupervised representation learning via image reconstruction (MSE loss).
  2. Visual evaluation of MRI reconstructions.
  3. Unsupervised GMM clustering on the autoencoder's latent features.
"""

import os
import sys

os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")
os.environ["MPLBACKEND"] = "Agg"

import matplotlib
matplotlib.use("Agg")

# Project setup: locate root, register utils/preprocessing, set working directory
_here = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = _here if os.path.exists(os.path.join(_here, "model_utils.py")) else os.path.dirname(_here)
sys.path[:0] = [os.path.join(PROJECT_ROOT, d) for d in ("01_data_exploration_preprocessing", "utils")]
os.chdir(PROJECT_ROOT)

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from keras.layers import (
    Conv2D,
    Conv2DTranspose,
    Input,
    MaxPooling2D,
)
from keras.models import Model
from keras.utils import to_categorical
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, confusion_matrix, normalized_mutual_info_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from data_exploration import SEED, classes, section, show, testing_folder_path, training_folder_path
from model_utils import ModelTrainer, free_gpu_memory, plot_confusion, show_and_save
from preprocessing import image_size, normalize_and_encode, preprocess_dataset

import torch
torch.set_num_threads(4)

# ============================================================
# Configuration
# ============================================================
batch_size   = 32
ae_epochs    = 30
patience     = 5
results_dir  = os.path.join(_here, "results", "autoencoder")

keras.utils.set_random_seed(SEED)


# ============================================================
# Object-Oriented Autoencoder Architecture
# ============================================================
class ConvAutoencoder:
    """Convolutional Autoencoder for unsupervised feature extraction and GMM clustering."""

    def __init__(self, input_shape=(128, 128, 3), num_classes=4):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.encoder = None
        self.decoder = None
        self.autoencoder = None
        self._build_components()

    def _build_components(self):
        """Construct the encoder and decoder sub-networks and link them into an autoencoder."""
        # --- Encoder Network ---
        enc_inputs = Input(shape=self.input_shape, name="encoder_input")
        x = Conv2D(32, (3, 3), activation="relu", padding="same", name="enc_conv1")(enc_inputs)
        x = MaxPooling2D((2, 2), padding="same", name="enc_pool1")(x)  # 64x64x32
        x = Conv2D(64, (3, 3), activation="relu", padding="same", name="enc_conv2")(x)
        x = MaxPooling2D((2, 2), padding="same", name="enc_pool2")(x)  # 32x32x64
        x = Conv2D(128, (3, 3), activation="relu", padding="same", name="enc_conv3")(x)
        enc_outputs = MaxPooling2D((2, 2), padding="same", name="enc_pool3")(x)  # 16x16x128 (Bottleneck)
        self.encoder = Model(enc_inputs, enc_outputs, name="encoder")

        # --- Decoder Network ---
        dec_inputs = Input(shape=enc_outputs.shape[1:], name="decoder_input")
        y = Conv2DTranspose(128, (3, 3), strides=2, activation="relu", padding="same", name="dec_deconv1")(dec_inputs)
        y = Conv2DTranspose(64, (3, 3), strides=2, activation="relu", padding="same", name="dec_deconv2")(y)
        y = Conv2DTranspose(32, (3, 3), strides=2, activation="relu", padding="same", name="dec_deconv3")(y)
        dec_outputs = Conv2D(self.input_shape[-1], (3, 3), activation="sigmoid", padding="same", name="dec_output")(y)
        self.decoder = Model(dec_inputs, dec_outputs, name="decoder")

        # --- End-to-End Autoencoder ---
        ae_outputs = self.decoder(self.encoder(enc_inputs))
        self.autoencoder = Model(enc_inputs, ae_outputs, name="Conv_Autoencoder")

    def plot_reconstructions(self, x_test, num_images=8, save_path=None):
        """Plot a grid comparing original test MRI images with their reconstructed counterparts."""
        indices = np.linspace(0, len(x_test) - 1, num_images).astype(int)
        samples = x_test[indices]
        reconstructions = self.autoencoder.predict(samples, verbose=0)

        plt.figure(figsize=(16, 4))
        for i in range(num_images):
            # Original Image
            ax1 = plt.subplot(2, num_images, i + 1)
            plt.imshow(samples[i])
            ax1.set_title("Original", fontsize=9)
            plt.axis("off")

            # Reconstructed Image
            ax2 = plt.subplot(2, num_images, num_images + i + 1)
            plt.imshow(np.clip(reconstructions[i], 0, 1))
            ax2.set_title("Reconstructed", fontsize=9)
            plt.axis("off")

        plt.suptitle("Convolutional Autoencoder: Original vs. Reconstructed Test MRIs", fontsize=13)
        plt.tight_layout()
        show_and_save(save_path)


# ============================================================
# Main Execution Pipeline
# ============================================================
if __name__ == "__main__":
    os.makedirs(results_dir, exist_ok=True)

    # ------------------------------------------------------------
    # Step 1: Load and Preprocess the Dataset
    # ------------------------------------------------------------
    section("Step 1: Load and Preprocess the Dataset")
    train_images, train_labels = preprocess_dataset(training_folder_path, size=image_size)
    test_images,  test_labels  = preprocess_dataset(testing_folder_path, size=image_size)

    x_train_full, y_train_full = normalize_and_encode(train_images, train_labels)
    x_test,       y_test       = normalize_and_encode(test_images,  test_labels)

    # ------------------------------------------------------------
    # Step 2: Split Training Data into Train and Validation
    # ------------------------------------------------------------
    section("Step 2: Split Data for Unsupervised & Downstream Tasks")
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full, y_train_full, test_size=0.20, stratify=train_labels, random_state=SEED
    )

    show("Dataset splits", pd.DataFrame({
        "Images": [len(x_train), len(x_val), len(x_test)],
        "Image shape": [x_train.shape[1:], x_val.shape[1:], x_test.shape[1:]],
        "Labels shape": [y_train.shape[1:], y_val.shape[1:], y_test.shape[1:]]},
        index=["Training", "Validation", "Testing"]))

    # ------------------------------------------------------------
    # Step 3: Unsupervised Pre-training (Image Reconstruction)
    # ------------------------------------------------------------
    section("Step 3: Unsupervised Training - Convolutional Autoencoder")
    cae = ConvAutoencoder(input_shape=(*image_size, 3), num_classes=len(classes))
    ae_checkpoint = os.path.join(results_dir, "convolutional_autoencoder_best.keras")

    if os.path.exists(ae_checkpoint):
        print(f"Loading trained autoencoder from {ae_checkpoint}...")
        cae.autoencoder = keras.models.load_model(ae_checkpoint)
        cae.encoder = cae.autoencoder.get_layer("encoder")
    else:
        # In unsupervised learning: target is input itself (y = x), loss is MSE, no accuracy metric
        ae_trainer = ModelTrainer(
            model=cae.autoencoder,
            model_name="Convolutional Autoencoder",
            x_train=x_train, y_train=x_train,
            x_val=x_val,     y_val=x_val,
            x_test=x_test,   y_test=x_test,
            class_names=None,
            optimizer="adam",
            loss_function="mse",
            metrics=[],
            batch_size=batch_size,
            no_epochs=ae_epochs,
            patience=patience,
            results_dir=results_dir,
            verbosity=2,
        )
        ae_history = ae_trainer.train()
        ae_score, _ = ae_trainer.evaluate()

    cae.autoencoder.compile(optimizer="adam", loss="mse")
    ae_test_loss = cae.autoencoder.evaluate(x_test, x_test, verbose=0)
    print(f"\nAutoencoder Test Reconstruction MSE Loss: {ae_test_loss:.5f}")

    # Visual inspection of reconstructions on unseen test images
    cae.plot_reconstructions(
        x_test,
        num_images=8,
        save_path=os.path.join(results_dir, "autoencoder_reconstructions.png")
    )

    # ------------------------------------------------------------
    # Step 4: Unsupervised Clustering with GMM on Autoencoder Features
    # ------------------------------------------------------------
    section("Step 4: Gaussian Mixture Model (GMM) on Autoencoder Latent Features")
    # Global average pool the (16, 16, 128) bottleneck -> 128-D vector per MRI, then PCA -> 32-D for GMM
    z_train_lat = np.mean(cae.encoder.predict(x_train, batch_size=batch_size, verbose=0), axis=(1, 2))
    z_test_lat  = np.mean(cae.encoder.predict(x_test,  batch_size=batch_size, verbose=0), axis=(1, 2))

    scaler = StandardScaler()
    z_train_scaled = scaler.fit_transform(z_train_lat)
    z_test_scaled  = scaler.transform(z_test_lat)

    pca = PCA(n_components=32, random_state=SEED)
    z_train_pca = pca.fit_transform(z_train_scaled)
    z_test_pca  = pca.transform(z_test_scaled)

    gmm = GaussianMixture(n_components=len(classes), covariance_type="full", n_init=5, random_state=SEED)
    gmm.fit(z_train_pca)
    gmm_clusters = gmm.predict(z_test_pca)

    sil = silhouette_score(z_test_pca, gmm_clusters)
    ari = adjusted_rand_score(test_labels, gmm_clusters)
    nmi = normalized_mutual_info_score(test_labels, gmm_clusters)

    cm_raw = confusion_matrix(test_labels, gmm_clusters)
    row_ind, col_ind = linear_sum_assignment(-cm_raw)
    cluster_to_class = {col: row for row, col in zip(row_ind, col_ind)}
    gmm_preds = np.array([cluster_to_class[c] for c in gmm_clusters])
    gmm_acc = np.mean(gmm_preds == test_labels)

    show("GMM Clustering Metrics (Autoencoder 128-D -> PCA 32-D)", pd.DataFrame({
        "Metric": ["Silhouette Score", "Adjusted Rand Index (ARI)", "Normalized Mutual Info (NMI)", "Cluster Purity / Accuracy"],
        "Value": [f"{sil:.4f}", f"{ari:.4f}", f"{nmi:.4f}", f"{gmm_acc:.2%}"],
    }))

    plot_confusion(y_test, to_categorical(gmm_preds, num_classes=len(classes)),
                   classes, "Autoencoder + GMM",
                   save_path=os.path.join(results_dir, "autoencoder_gmm_confusion_matrix.png"))

    # 2D PCA projection of test embeddings colored by GMM cluster vs true label
    pca_2d = PCA(n_components=2, random_state=SEED).fit_transform(z_test_scaled)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for i, name in enumerate(classes):
        mask_true = test_labels == i
        mask_gmm  = gmm_preds == i
        axes[0].scatter(pca_2d[mask_true, 0], pca_2d[mask_true, 1], s=12, alpha=0.6, label=name)
        axes[1].scatter(pca_2d[mask_gmm, 0],  pca_2d[mask_gmm, 1],  s=12, alpha=0.6, label=name)
    axes[0].set_title("True Tumor Classes (2D PCA of AE Latent)")
    axes[1].set_title(f"GMM Clusters (Accuracy: {gmm_acc:.2%})")
    for ax in axes:
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    plt.tight_layout()
    show_and_save(os.path.join(results_dir, "autoencoder_gmm_clusters.png"))

    # Free memory
    free_gpu_memory()
    print("\n[SUCCESS] Unsupervised Autoencoder + GMM pipeline completed successfully.")
