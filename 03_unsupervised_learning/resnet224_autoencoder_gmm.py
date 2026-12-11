# -*- coding: utf-8 -*-
"""
@author: Haripriya Gounalan

Best feature source only: tuned ResNet50 224 backbone -> convolutional autoencoder (32-dim bottleneck) -> Gaussian Mixture.

(pretrained_resnet50_tuning_224.py, 95.96% test accuracy). The backbone was fine-tuned with labels;
the autoencoder and the clustering use none.

  Step 1 - Load and preprocess the images at 224x224 (same crop, resize and train/validation split as the other scripts)
  Step 2 - Feature extraction with the frozen backbone of the tuned ResNet50 224 -> 7x7x2048 feature maps
  Step 3 - Convolutional autoencoder trained on reconstruction only (MSE); its 32-dim bottleneck is the code
  Step 4 - Gaussian Mixture (4 clusters, full covariance) fitted on the standardized training codes without labels;
           each cluster is named after one class with the Hungarian method (training labels)
  Step 5 - Evaluation: validation and test accuracy / macro F1, ARI, NMI, silhouette; loss curve, confusion matrix, UMAP

Run (from the project folder):  python -u "03_unsupervised_learning/resnet224_autoencoder_gmm.py"
"""

import os
import sys
import time
os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")

_here = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = _here if os.path.exists(os.path.join(_here, "model_utils.py")) else os.path.dirname(_here)
sys.path[:0] = [os.path.join(PROJECT_ROOT, d) for d in ("01_data_exploration_preprocessing", "utils")]
os.chdir(PROJECT_ROOT)

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from keras.applications.resnet50 import preprocess_input
from keras.layers import Conv2D, Dense, Flatten, Input, Reshape
from keras.models import Model
from scipy.optimize import linear_sum_assignment
from scipy.stats import multivariate_normal
from sklearn.metrics import (accuracy_score, adjusted_rand_score, classification_report, confusion_matrix, f1_score,
                             normalized_mutual_info_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from umap import UMAP                                                    # pip install umap-learn

from data_exploration import SEED, classes, section, show, testing_folder_path, training_folder_path
from model_utils import free_gpu_memory, plot_training_history, show_and_save
from preprocessing import preprocess_dataset

# ============================================================
# Configuration
# ============================================================
image_size  = (224, 224)
n_clusters  = len(classes)           # 4 groups (the number of tumor classes is known)
latent_dim  = 32                     # autoencoder bottleneck: the code used for clustering
ae_epochs   = 60
ae_patience = 8
ae_batch    = 64
backbone_path = os.path.join(PROJECT_ROOT, "04_pretrained_model_finetuning", "results",
                             "pretrained_resnet50_tuning_224", "resnet50_tuned_best.keras")
name        = "ResNet50 tuned 224 + autoencoder + Gaussian Mixture"
results_dir = os.path.join(_here, "results", "resnet224_autoencoder_gmm")
os.makedirs(results_dir, exist_ok=True)


# ============================================================
# Step 2: Feature Extraction
# ============================================================
def extract_features(base, images, batch_size=32):
    """7x7x2048 feature maps for every image, in batches (float16 to save RAM)."""
    maps = np.empty((len(images), image_size[0] // 32, image_size[1] // 32, 2048), dtype=np.float16)
    with torch.no_grad():                                                   # inference only: no gradients kept
        for start in range(0, len(images), batch_size):
            batch = preprocess_input(images[start:start + batch_size].astype("float32"))   # same scaling as in training
            maps[start:start + batch_size] = keras.ops.convert_to_numpy(base(batch, training=False))
    return maps


# ============================================================
# Step 3: Convolutional Autoencoder
# ============================================================
class Batches(keras.utils.PyDataset):
    """Feeds the selected feature maps to the autoencoder as float32 batches (input = target), divided by scale."""

    def __init__(self, data, indices, scale, batch_size, shuffle):
        super().__init__()
        self.data, self.scale, self.batch_size, self.shuffle = data, scale, batch_size, shuffle
        self.order = np.array(indices)
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.order) / self.batch_size))

    def __getitem__(self, i):
        x = self.data[np.sort(self.order[i * self.batch_size:(i + 1) * self.batch_size])].astype("float32") / self.scale
        return x, x

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.order)


def build_autoencoder(input_shape):
    """Convolutional autoencoder on the ResNet50 feature maps with a dense 32-dim bottleneck
    (same layers as unsupervised_clustering.py: 1x1 and 3x3 convolutions shrink the 2048 channels; the decoder mirrors them)."""
    inputs = Input(shape=input_shape)
    x = Conv2D(512, 1, activation="relu")(inputs)                          # mix channels
    x = Conv2D(128, 3, padding="same", activation="relu")(x)               # spatial patterns
    x = Conv2D(32, 3, padding="same", activation="relu")(x)
    side = x.shape[1]
    latent = Dense(latent_dim, name="latent")(Flatten()(x))                # 32-dim code used for clustering
    encoder = Model(inputs, latent, name="encoder")

    y = Dense(side * side * 32, activation="relu")(latent)
    y = Reshape((side, side, 32))(y)
    y = Conv2D(128, 3, padding="same", activation="relu")(y)
    y = Conv2D(512, 3, padding="same", activation="relu")(y)
    outputs = Conv2D(2048, 1, activation="relu")(y)                        # ResNet features are >= 0 (after ReLU)
    autoencoder = Model(inputs, outputs, name="Conv_Autoencoder")
    autoencoder.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return autoencoder, encoder


def encode(encoder, data, scale, batch_size=64):
    """32-dim code of every image (inference only)."""
    with torch.no_grad():
        return np.concatenate([keras.ops.convert_to_numpy(encoder(data[i:i + batch_size].astype("float32") / scale,
                                                                  training=False))
                               for i in range(0, len(data), batch_size)])


# ============================================================
# Step 4: Gaussian Mixture Clustering
# ============================================================
def cluster_mapping(true, clusters):
    """Hungarian method: the one-to-one cluster -> class mapping with the most matches (training set)."""
    counts = pd.crosstab(clusters, true).reindex(index=range(n_clusters), columns=range(n_clusters), fill_value=0)
    rows, cols = linear_sum_assignment(-counts.values)
    return np.array([dict(zip(rows, cols))[c] for c in range(n_clusters)])


def gmm_clusters(params, z):
    """Most likely Gaussian for each standardized code (same rule as the demo, from the saved parameters)."""
    log_likelihood = np.stack([np.log(w) + np.atleast_1d(multivariate_normal(m, c, allow_singular=True).logpdf(z))
                               for m, c, w in zip(params["means"], params["covariances"], params["weights"])], axis=1)
    return log_likelihood.argmax(1)


# ============================================================
# Step 5: Cluster composition plot
# ============================================================
def plot_cluster_composition(y_true, clusters, save_path):
    """Top: each cluster as a stacked bar, images of its main class vs other classes (purest to most mixed).
    Bottom: actual number of images per class (grey if no cluster is led by that class)."""
    table = pd.crosstab(clusters, y_true).reindex(index=range(n_clusters), columns=range(n_clusters), fill_value=0)
    rows = []
    for k, counts in table.iterrows():
        main = int(counts.idxmax())
        others = counts.drop(main)
        rows.append({"cluster": k, "main": main, "n_main": int(counts[main]), "total": int(counts.sum()),
                     "others": others[others > 0].sort_values(ascending=False)})
    rows.sort(key=lambda r: r["n_main"] / max(r["total"], 1), reverse=True)
    purity = sum(r["n_main"] for r in rows) / len(y_true)
    own_cluster = {r["main"] for r in rows}

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 10), gridspec_kw={"height_ratios": [1.5, 1]})
    x = np.arange(len(rows))
    n_main = np.array([r["n_main"] for r in rows])
    top.bar(x, n_main, 0.6, color="#2A9D8F", label="Main class of the cluster")
    top.bar(x, [r["total"] - r["n_main"] for r in rows], 0.6, bottom=n_main, color="#E76F51", label="Other classes")
    for i, r in enumerate(rows):
        detail = ", ".join(f"{n} {classes[c]}" for c, n in r["others"].items())
        top.text(i, r["total"] + 8, f"{r['n_main']}/{r['total']} ({r['n_main'] / max(r['total'], 1):.1%})"
                 + (f"\n+{detail}" if detail else ""), ha="center", va="bottom", fontsize=9)
    top.set_xticks(x, [f"Cluster {r['cluster']}\n{classes[r['main']]}" for r in rows])
    top.set(xlabel="Cluster and its main class, purest to most mixed", ylabel="Number of test images",
            ylim=(0, max(r["total"] for r in rows) * 1.3))
    top.set_title(f"{name} (k = {n_clusters}) - test cluster composition\n", fontsize=13)
    top.text(0.5, 1.02, f"{len(y_true):,} images  ·  {n_clusters} clusters  ·  {len(own_cluster)} classes lead a "
                        f"cluster  ·  purity {purity:.1%}", transform=top.transAxes, ha="center", color="grey",
             fontsize=11)
    top.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))

    per_class = pd.Series(y_true).value_counts().reindex(range(n_clusters), fill_value=0)
    bars = bottom.bar(classes, per_class.values, 0.6,
                      color=["#F4A261" if c in own_cluster else "#BDBDBD" for c in range(n_clusters)])
    bottom.bar_label(bars, fontsize=10)
    missing = n_clusters - len(own_cluster)
    bottom.set(xlabel="True class", ylabel="Number of test images", ylim=(0, per_class.max() * 1.2))
    bottom.set_title(f"Actual images per class  ·  {n_clusters} classes  ·  "
                     f"{'every class has its own cluster' if missing == 0 else f'{missing} without own cluster'}",
                     color="grey", fontsize=11)
    for ax in (top, bottom):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    named = table.set_axis([f"Cluster {k}" for k in table.index]).set_axis(classes, axis=1)
    print(f"\nCluster composition (test set):\n{named}\nPurity: {purity:.2%}")
    plt.tight_layout()
    show_and_save(save_path)


if __name__ == "__main__":
    start_time = time.time()
    keras.utils.set_random_seed(SEED)

    # ============================================================
    # Step 1: Load and Preprocess the Data
    # ============================================================
    section("Step 1: Load and Preprocess the Data (224x224)")
    train_images, train_labels = preprocess_dataset(training_folder_path, size=image_size)
    test_images,  test_labels  = preprocess_dataset(testing_folder_path,  size=image_size)
    idx_train, idx_val = train_test_split(np.arange(len(train_labels)), test_size=0.20,
                                          stratify=train_labels, random_state=SEED)   # same split as the other scripts
    y_train, y_val, y_test = train_labels[idx_train], train_labels[idx_val], test_labels
    show("Images", pd.DataFrame({"Images": [len(idx_train), len(idx_val), len(test_labels)]},
                                index=["Training (autoencoder + clustering)", "Validation", "Testing"]))

    # ============================================================
    # Step 2: Feature Extraction
    # ============================================================
    section("Step 2: Feature Extraction (tuned ResNet50 224 backbone, frozen)")
    print(f"    Backbone: {os.path.relpath(backbone_path, PROJECT_ROOT)}")
    base = keras.models.load_model(backbone_path).get_layer("resnet50")
    base.trainable = False
    train_data, test_data = extract_features(base, train_images), extract_features(base, test_images)
    del base, train_images, test_images
    free_gpu_memory()
    scale = float(np.percentile(train_data[idx_train[::10]].astype("float32"), 99.9))   # features -> about 0..1
    print(f"    Autoencoder input: {train_data.shape[1:]} per image (scale {scale:.3f})")

    # ============================================================
    # Step 3: Convolutional Autoencoder (reconstruction only, no labels)
    # ============================================================
    section("Step 3: Convolutional Autoencoder (32-dim bottleneck)")
    keras.utils.set_random_seed(SEED)
    autoencoder, encoder = build_autoencoder(train_data.shape[1:])
    autoencoder.summary()
    history = autoencoder.fit(
        Batches(train_data, idx_train, scale, ae_batch, shuffle=True),
        validation_data=Batches(train_data, idx_val, scale, ae_batch, shuffle=False),
        epochs=ae_epochs, verbose=2,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=ae_patience, restore_best_weights=True),
                   keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6)])
    pd.DataFrame(history.history).to_csv(os.path.join(results_dir, "autoencoder_history.csv"), index=False)
    code_train, code_test = encode(encoder, train_data, scale), encode(encoder, test_data, scale)
    encoder.save(os.path.join(results_dir, "encoder.keras"))
    best_val_loss = float(min(history.history["val_loss"]))
    del autoencoder, encoder, train_data, test_data
    free_gpu_memory()

    # ============================================================
    # Step 4: Gaussian Mixture Clustering (no labels), clusters named with the training labels
    # ============================================================
    section("Step 4: Gaussian Mixture Clustering (4 clusters)")
    code_train, code_test = code_train.astype("float64"), code_test.astype("float64")
    scaler = StandardScaler().fit(code_train[idx_train])
    z_train, z_val, z_test = (scaler.transform(code_train[idx_train]), scaler.transform(code_train[idx_val]),
                              scaler.transform(code_test))
    gmm = GaussianMixture(n_clusters, covariance_type="full", n_init=5, random_state=SEED).fit(z_train)
    params = {"means": gmm.means_, "covariances": gmm.covariances_, "weights": gmm.weights_}
    train_clusters, test_clusters = gmm_clusters(params, z_train), gmm_clusters(params, z_test)
    to_class = cluster_mapping(y_train, train_clusters)
    val_pred, test_pred = to_class[gmm_clusters(params, z_val)], to_class[test_clusters]
    np.savez(os.path.join(results_dir, "clustering.npz"), **params, method_name="Gaussian Mixture",
             scaler_mean=scaler.mean_, scaler_scale=scaler.scale_, mapping=to_class, scale=scale)

    # ============================================================
    # Step 5: Evaluation
    # ============================================================
    section("Step 5: Evaluation")
    result = {"Model": name, "AE val loss": best_val_loss,
              "Train accuracy": accuracy_score(y_train, to_class[train_clusters]),
              "Val accuracy": accuracy_score(y_val, val_pred),
              "Val macro F1": f1_score(y_val, val_pred, average="macro"),
              "Silhouette": silhouette_score(z_train, train_clusters, sample_size=3000, random_state=SEED),
              "Test ARI": adjusted_rand_score(y_test, test_clusters),
              "Test NMI": normalized_mutual_info_score(y_test, test_clusters),
              "Test accuracy": accuracy_score(y_test, test_pred),
              "Test macro F1": f1_score(y_test, test_pred, average="macro")}
    results = pd.DataFrame([result]).set_index("Model")
    results.to_csv(os.path.join(results_dir, "results.csv"))
    show("Result", results.round(4).T)
    pd.DataFrame({"true_label": [classes[i] for i in y_test],
                  "cluster_label": [classes[i] for i in test_pred]}).to_csv(
        os.path.join(results_dir, "test_predictions.csv"), index=False)

    plot_training_history(history, "loss", f"{name}: autoencoder reconstruction loss",
                          save_path=os.path.join(results_dir, "autoencoder_loss.png"))

    matrix = confusion_matrix(y_test, test_pred, labels=range(n_clusters))
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", ax=ax, xticklabels=classes, yticklabels=classes,
                cbar_kws={"label": "Number of test images"})
    ax.set(xlabel="Predicted label", ylabel="True label",
           title=f"{name}\nTest Confusion Matrix (accuracy {accuracy_score(y_test, test_pred):.2%})")
    plt.setp(ax.get_yticklabels(), rotation=0)
    print("\nConfusion Matrix:\n", matrix)
    print("\nClassification Report (test set):\n",
          classification_report(y_test, test_pred, target_names=classes, digits=3, zero_division=0))
    plt.tight_layout()
    show_and_save(os.path.join(results_dir, "confusion_matrix.png"))

    points = UMAP(n_components=2, n_neighbors=30, min_dist=0.1, random_state=SEED).fit(z_train).transform(z_test)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, labels, colour_by in [(axes[0], y_test, "True class"), (axes[1], test_pred, "Cluster (mapped to a class)")]:
        for c, cls in enumerate(classes):
            ax.scatter(*points[labels == c].T, s=6, alpha=0.7, label=cls)
        ax.set(title=colour_by, xticks=[], yticks=[])
        ax.legend(markerscale=2)
    fig.suptitle(f"{name}: autoencoder codes of the test images (UMAP)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    show_and_save(os.path.join(results_dir, "umap.png"))

    plot_cluster_composition(y_test, test_clusters, os.path.join(results_dir, "cluster_composition.png"))
    print(f"\nTotal time: {(time.time() - start_time) / 60:.1f} min")
