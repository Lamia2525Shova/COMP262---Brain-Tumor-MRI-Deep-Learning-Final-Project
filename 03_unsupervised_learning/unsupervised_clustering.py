# -*- coding: utf-8 -*-
"""
@author: Haripriya Gounalan

Unsupervised learning: convolutional autoencoder + Gaussian Mixture clustering, four feature sources.
Only the input of the autoencoder changes between the experiments; everything else is identical
(128x128 images, same split, 32-dim autoencoder bottleneck, Gaussian Mixture with 4 clusters, same evaluation).

  Experiment 1 - Raw images      : the autoencoder learns directly from the pixels (no feature extraction, no labels)
  Experiment 2 - ResNet50 ImageNet: frozen ResNet50 with its pretrained ImageNet weights -> 4x4x2048 feature maps
  Experiment 3 - ResNet50 fine-tuned: backbone of our baseline fine-tuned ResNet50 128 (pretrained_resnet50_128.py,
                                     Stage 2: conv5_x fine-tuned with default settings)
  Experiment 4 - ResNet50 SOTA    : backbone of our best tuned ResNet50 128 (pretrained_resnet50_tuning_128.py,
                                     Keras Tuner best settings)
  Experiments 1-2 use no labels at all; in 3-4 the backbone was fine-tuned with labels, the autoencoder and
  clustering still use none.

  Step 1 - Load and preprocess the images at 128x128 (same crop, resize and train/validation split as the other scripts)
  Step 2 - Feature extraction with the frozen backbone (experiments 2-4)
  Step 3 - Convolutional autoencoder trained on reconstruction only (MSE); its 32-dim bottleneck is the code
  Step 4 - Gaussian Mixture (4 clusters, full covariance) fitted on the standardized training codes without labels;
           each cluster is named after one class with the Hungarian method (training labels)
  Step 5 - Evaluation of all four: validation and test accuracy / macro F1, ARI, NMI, silhouette, comparison chart.
           Own figures (autoencoder loss, confusion matrix, UMAP) for experiment 1 (raw images), experiment 2 (ImageNet)
           and the best experiment (highest validation macro F1, files starting with best_)

Run (from the project folder):  python -u "03_unsupervised_learning/unsupervised_clustering.py"
Results go to 03_unsupervised_learning/results/unsupervised_clustering/, including each trained encoder and
clustering (<experiment>_encoder.keras, <experiment>_clustering.npz) for the demo.
"""

import os
import sys
import time
os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")

# Project setup (same as the other scripts): the shared folders are importable and paths are relative to the project folder
_here = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = _here if os.path.exists(os.path.join(_here, "model_utils.py")) else os.path.dirname(_here)
sys.path[:0] = [os.path.join(PROJECT_ROOT, d) for d in ("01_data_exploration_preprocessing", "utils")]
os.chdir(PROJECT_ROOT)

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from keras.applications import ResNet50
from keras.applications.resnet50 import preprocess_input
from keras.layers import Conv2D, Conv2DTranspose, Dense, Flatten, Input, Reshape
from keras.models import Model
import seaborn as sns
import torch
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
image_size  = (128, 128)
n_clusters  = len(classes)           # 4 groups (the number of tumor classes is known)
latent_dim  = 32                     # autoencoder bottleneck: the code used for clustering
ae_epochs   = 60
ae_patience = 8
ae_batch    = 64
models_dir  = os.path.join(PROJECT_ROOT, "04_pretrained_model_finetuning", "results")
experiments = {   # key: (name in tables and plots, saved ResNet50 128 model whose backbone gives the features)
    "raw":        ("Raw images", None),
    "imagenet":   ("ResNet50 ImageNet (frozen)", "imagenet"),
    "fine_tuned": ("ResNet50 fine-tuned (baseline)",
                   os.path.join(models_dir, "pretrained_resnet50_128", "resnet50_stage2_fine_tuned_best.keras")),
    "sota":       ("ResNet50 SOTA (tuned)",
                   os.path.join(models_dir, "pretrained_resnet50_128_tuning", "resnet50_tuned_best.keras")),
}
results_dir = os.path.join(_here, "results", "unsupervised_clustering")
os.makedirs(results_dir, exist_ok=True)


# ============================================================
# Step 2: Feature Extraction
# ============================================================
def resnet_backbone(source):
    """Frozen ResNet50 without its head: ImageNet weights, or the backbone of one of our saved ResNet50 128 models."""
    if source == "imagenet":
        base = ResNet50(weights="imagenet", include_top=False, input_shape=(*image_size, 3))
    else:
        base = keras.models.load_model(source).get_layer("resnet50")
    base.trainable = False
    return base


def extract_features(base, images, batch_size=32):
    """4x4x2048 feature maps for every image, in batches (float16 to save RAM)."""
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
    """Feeds the selected images or feature maps to the autoencoder as float32 batches (input = target), divided by scale."""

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
    """Convolutional autoencoder with a dense 32-dim bottleneck.
    Raw images (128x128x3): four stride-2 convolutions down to 8x8, transposed convolutions back up, sigmoid output.
    ResNet50 feature maps (4x4x2048): 1x1 and 3x3 convolutions shrink the 2048 channels; the decoder mirrors them."""
    inputs = Input(shape=input_shape)
    if input_shape[-1] == 3:                                               # raw images
        x = inputs
        for filters in (32, 64, 128, 256):
            x = Conv2D(filters, 3, strides=2, padding="same", activation="relu")(x)   # 64 -> 32 -> 16 -> 8
        x = Conv2D(32, 3, padding="same", activation="relu")(x)
    else:                                                                  # ResNet50 feature maps
        x = Conv2D(512, 1, activation="relu")(inputs)                      # mix channels
        x = Conv2D(128, 3, padding="same", activation="relu")(x)           # spatial patterns
        x = Conv2D(32, 3, padding="same", activation="relu")(x)
    side = x.shape[1]
    latent = Dense(latent_dim, name="latent")(Flatten()(x))                # 32-dim code used for clustering
    encoder = Model(inputs, latent, name="encoder")

    y = Dense(side * side * 32, activation="relu")(latent)
    y = Reshape((side, side, 32))(y)
    if input_shape[-1] == 3:
        for filters in (256, 128, 64, 32):
            y = Conv2DTranspose(filters, 3, strides=2, padding="same", activation="relu")(y)   # 8 -> 128
        outputs = Conv2D(3, 3, padding="same", activation="sigmoid")(y)                       # pixels in 0..1
    else:
        y = Conv2D(128, 3, padding="same", activation="relu")(y)
        y = Conv2D(512, 3, padding="same", activation="relu")(y)
        outputs = Conv2D(2048, 1, activation="relu")(y)                    # ResNet features are >= 0 (after ReLU)
    autoencoder = Model(inputs, outputs, name="Conv_Autoencoder")
    autoencoder.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return autoencoder, encoder


def encode(encoder, data, scale, batch_size=64):
    """32-dim code of every image (inference only: no gradients, small batches for the 4 GB GPU)."""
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


def plot_experiment(out, y_test, prefix):
    """Plots of one experiment: autoencoder loss, test confusion matrix and UMAP 2D of the test codes
    (UMAP fitted on the training codes, no labels; left coloured by true class, right by cluster)."""
    plot_training_history(out["history"], "loss", f"{out['name']}: autoencoder reconstruction loss",
                          save_path=os.path.join(results_dir, f"{prefix}_autoencoder_loss.png"))

    matrix = confusion_matrix(y_test, out["test_pred"], labels=range(n_clusters))
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", ax=ax, xticklabels=classes, yticklabels=classes,
                cbar_kws={"label": "Number of test images"})
    ax.set(xlabel="Predicted label", ylabel="True label",
           title=f"{out['name']} + autoencoder + Gaussian Mixture\nTest Confusion Matrix "
                 f"(accuracy {accuracy_score(y_test, out['test_pred']):.2%})")
    plt.setp(ax.get_yticklabels(), rotation=0)
    print(f"\n{out['name']} Confusion Matrix:\n", matrix)
    print(f"\n{out['name']} Classification Report (test set):\n",
          classification_report(y_test, out["test_pred"], target_names=classes, digits=3, zero_division=0))
    plt.tight_layout()
    show_and_save(os.path.join(results_dir, f"{prefix}_confusion_matrix.png"))

    points = UMAP(n_components=2, n_neighbors=30, min_dist=0.1, random_state=SEED).fit(
        out["z_train"]).transform(out["z_test"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, labels, colour_by in [(axes[0], y_test, "True class"), (axes[1], out["test_pred"], "Cluster (mapped to a class)")]:
        for c, cls in enumerate(classes):
            ax.scatter(*points[labels == c].T, s=6, alpha=0.7, label=cls)
        ax.set(title=colour_by, xticks=[], yticks=[])
        ax.legend(markerscale=2)
    fig.suptitle(f"{out['name']}: autoencoder codes of the test images (UMAP)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    show_and_save(os.path.join(results_dir, f"{prefix}_umap.png"))


def plot_comparison(results):
    """Bar chart: test accuracy and macro F1 of the four experiments."""
    x, width = np.arange(len(results)), 0.38
    fig, ax = plt.subplots(figsize=(10, 5))
    for offset, metric, color in [(-width / 2, "Test accuracy", "#3C6E8F"), (width / 2, "Test macro F1", "#B5651D")]:
        bars = ax.bar(x + offset, results[metric], width, label=metric, color=color)
        ax.bar_label(bars, fmt="%.3f", fontsize=9)
    ax.set_xticks(x, [label.replace(" (", "\n(") for label in results.index], fontsize=10)   # two lines, no overlap
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Autoencoder + Gaussian Mixture: effect of the feature source (test set)", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    show_and_save(os.path.join(results_dir, "experiments_comparison.png"))


if __name__ == "__main__":
    start_time = time.time()
    keras.utils.set_random_seed(SEED)

    # ============================================================
    # Step 1: Load and Preprocess the Data
    # ============================================================
    section("Step 1: Load and Preprocess the Data (128x128)")
    train_images, train_labels = preprocess_dataset(training_folder_path, size=image_size)
    test_images,  test_labels  = preprocess_dataset(testing_folder_path,  size=image_size)
    idx_train, idx_val = train_test_split(np.arange(len(train_labels)), test_size=0.20,
                                          stratify=train_labels, random_state=SEED)   # same split as the other scripts
    y_train, y_val, y_test = train_labels[idx_train], train_labels[idx_val], test_labels
    show("Images", pd.DataFrame({"Images": [len(idx_train), len(idx_val), len(test_labels)]},
                                index=["Training (autoencoder + clustering)", "Validation", "Testing"]))

    rows, outputs = [], {}
    for number, (key, (name, source)) in enumerate(experiments.items(), start=1):
        title = f"Experiment {number}: {name}"

        # ============================================================
        # Step 2: Feature Extraction
        # ============================================================
        section(f"{title} - Step 2: Feature Extraction")
        if source is None:
            train_data, test_data, scale = train_images, test_images, 255.0          # pixels -> 0..1
            print("    No feature extraction: the autoencoder learns from the 128x128x3 images")
        else:
            print(f"    Backbone: {source if source == 'imagenet' else os.path.relpath(source, PROJECT_ROOT)}")
            base = resnet_backbone(source)
            train_data, test_data = extract_features(base, train_images), extract_features(base, test_images)
            del base
            free_gpu_memory()
            scale = float(np.percentile(train_data[idx_train[::10]].astype("float32"), 99.9))   # features -> about 0..1
        print(f"    Autoencoder input: {train_data.shape[1:]} per image")

        # ============================================================
        # Step 3: Convolutional Autoencoder (reconstruction only, no labels)
        # ============================================================
        section(f"{title} - Step 3: Convolutional Autoencoder")
        keras.utils.set_random_seed(SEED)
        autoencoder, encoder = build_autoencoder(train_data.shape[1:])
        if key in ("raw", "imagenet"):
            autoencoder.summary()
        history = autoencoder.fit(
            Batches(train_data, idx_train, scale, ae_batch, shuffle=True),
            validation_data=Batches(train_data, idx_val, scale, ae_batch, shuffle=False),
            epochs=ae_epochs, verbose=2,
            callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=ae_patience, restore_best_weights=True),
                       keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6)])
        pd.DataFrame(history.history).to_csv(os.path.join(results_dir, f"{key}_autoencoder_history.csv"), index=False)
        code_train, code_test = encode(encoder, train_data, scale), encode(encoder, test_data, scale)
        encoder.save(os.path.join(results_dir, f"{key}_encoder.keras"))
        best_val_loss = float(min(history.history["val_loss"]))
        del autoencoder, encoder
        if source is not None:
            del train_data, test_data
        free_gpu_memory()

        # ============================================================
        # Step 4: Gaussian Mixture Clustering (no labels), clusters named with the training labels
        # ============================================================
        section(f"{title} - Step 4-5: Gaussian Mixture Clustering and Evaluation")
        code_train, code_test = code_train.astype("float64"), code_test.astype("float64")
        scaler = StandardScaler().fit(code_train[idx_train])
        z_train, z_val, z_test = (scaler.transform(code_train[idx_train]), scaler.transform(code_train[idx_val]),
                                  scaler.transform(code_test))
        gmm = GaussianMixture(n_clusters, covariance_type="full", n_init=5, random_state=SEED).fit(z_train)
        params = {"means": gmm.means_, "covariances": gmm.covariances_, "weights": gmm.weights_}
        train_clusters, test_clusters = gmm_clusters(params, z_train), gmm_clusters(params, z_test)
        to_class = cluster_mapping(y_train, train_clusters)
        val_pred, test_pred = to_class[gmm_clusters(params, z_val)], to_class[test_clusters]
        np.savez(os.path.join(results_dir, f"{key}_clustering.npz"), **params, method_name="Gaussian Mixture",
                 scaler_mean=scaler.mean_, scaler_scale=scaler.scale_, mapping=to_class, scale=scale)

        # ============================================================
        # Step 5: Evaluation
        # ============================================================
        rows.append({"Experiment": f"{number}. {name}", "Labels in features": "no" if number <= 2 else "backbone only",
                     "AE val loss": best_val_loss,
                     "Val accuracy": accuracy_score(y_val, val_pred),
                     "Val macro F1": f1_score(y_val, val_pred, average="macro"),
                     "Silhouette": silhouette_score(z_train, train_clusters, sample_size=3000, random_state=SEED),
                     "Test ARI": adjusted_rand_score(y_test, test_clusters),
                     "Test NMI": normalized_mutual_info_score(y_test, test_clusters),
                     "Test accuracy": accuracy_score(y_test, test_pred),
                     "Test macro F1": f1_score(y_test, test_pred, average="macro")})
        show(title, pd.DataFrame([rows[-1]]).set_index("Experiment").round(4))
        pd.DataFrame({"true_label": [classes[i] for i in y_test],
                      "cluster_label": [classes[i] for i in test_pred]}).to_csv(
            os.path.join(results_dir, f"{key}_test_predictions.csv"), index=False)
        outputs[key] = {"name": title, "test_pred": test_pred,
                        "z_train": z_train, "z_test": z_test, "history": history, "val_f1": rows[-1]["Val macro F1"]}
        pd.DataFrame(rows).to_csv(os.path.join(results_dir, "experiments_results.csv"), index=False)   # saved as we go

    # ============================================================
    # Summary: all four experiments, then own figures for experiments 1 and 2 and the best experiment
    # ============================================================
    section("Summary: autoencoder + Gaussian Mixture with four feature sources (test set)")
    results = pd.DataFrame(rows).set_index("Experiment")
    results.to_csv(os.path.join(results_dir, "experiments_results.csv"))
    show("Experiments", results.round(4))
    plot_comparison(results)

    best_key = max(outputs, key=lambda k: outputs[k]["val_f1"])             # chosen on validation, not test
    print(f"\n    Best experiment (highest validation macro F1): {outputs[best_key]['name']}")
    # own figures for the two fully unsupervised experiments (1: raw images, 2: ImageNet) and for the best one
    for key in dict.fromkeys(["raw", "imagenet", best_key]):
        plot_experiment(outputs[key], y_test, f"best_{key}" if key == best_key else key)
    print(f"\nTotal time: {(time.time() - start_time) / 60:.1f} min")
