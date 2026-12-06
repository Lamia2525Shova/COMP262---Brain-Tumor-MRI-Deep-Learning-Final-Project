# -*- coding: utf-8 -*-
"""
This script investigates why the tuned CNN misses glioma test images.

It answers four questions:
    1. Do the missed gliomas differ from the correctly classified ones in their files (color mode, size, brightness, contrast)?
    2. Do test gliomas differ from training gliomas the same way (a sign of a different image source)?
    3. Where does the CNN look when it misses a glioma (Grad-CAM)?
    4. Where do the missed gliomas fall in the CNN's feature space (t-SNE of the last dense layer)?

Run tuned_cnn (cnn_tuning.py) first: this script reuses its saved model and test predictions.
"""

import os
import sys
os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")

# Project setup: same as the other scripts (find the project root, import shared folders, run from the root)
_here = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = _here if os.path.exists(os.path.join(_here, "model_utils.py")) else os.path.dirname(_here)
sys.path[:0] = [os.path.join(PROJECT_ROOT, d) for d in ("01_data_exploration_preprocessing", "utils")]
os.chdir(PROJECT_ROOT)

import hashlib

import cv2
import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from sklearn.manifold import TSNE

from data_exploration import SEED, classes, section, show, testing_folder_path, training_folder_path
from model_utils import show_and_save
from preprocessing import normalize_and_encode, preprocess_dataset

# ============================================================
# Configuration
# ============================================================
model_path       = os.path.join(_here, "results", "cnn_tuning", "tuned_cnn_best.keras")
predictions_path = os.path.join(_here, "results", "cnn_tuning", "tuned_cnn_test_predictions.csv")
results_dir      = os.path.join(_here, "results", "glioma_error_analysis")
images_per_grid  = 8          # images per row in the image grids

keras.utils.set_random_seed(SEED)
os.makedirs(results_dir, exist_ok=True)


# ============================================================
# File List (same order as preprocess_dataset, so rows match the predictions CSV)
# ============================================================
def list_files(dataset_path):
    """Return one row per image kept by preprocess_dataset: path, label, color mode and original size."""
    rows, seen = [], set()
    for label, folder in enumerate(classes):
        for filename in sorted(os.listdir(os.path.join(dataset_path, folder))):
            path = os.path.join(dataset_path, folder, filename)
            with open(path, "rb") as file:
                md5 = hashlib.md5(file.read()).hexdigest()
            if md5 in seen:                                     # duplicate: skipped by preprocess_dataset too
                continue
            seen.add(md5)
            gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if gray is None:                                    # unreadable: skipped by preprocess_dataset too
                continue
            with Image.open(path) as img:
                mode, (width, height) = img.mode, img.size
            brain = gray[gray > 45]                             # same threshold as crop_box: ignore the black background
            rows.append({"file": filename, "class": folder, "label": label,
                         "color_mode": "RGB" if mode in ("RGB", "RGBA", "P") else "grayscale",
                         "width": width, "height": height,
                         "brain_fraction": brain.size / gray.size,
                         "brightness": brain.mean() if brain.size else 0.0,
                         "contrast": brain.std() if brain.size else 0.0})
    return pd.DataFrame(rows)


# ============================================================
# Run Part of the Model (used for Grad-CAM and features)
# ============================================================
def run_layers(layers, x):
    """Pass x through the given layers in inference mode (augmentation and dropout switched off)."""
    for layer in layers:
        x = layer(x, training=False)
    return x


def last_conv_index(model):
    return max(i for i, layer in enumerate(model.layers) if isinstance(layer, keras.layers.Conv2D))


def extract_features(model, images, batch_size=64):
    """Output of the last hidden Dense layer (the CNN's own description of each image)."""
    dense_index = [i for i, layer in enumerate(model.layers) if isinstance(layer, keras.layers.Dense)][-2]
    features = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch = keras.ops.convert_to_tensor(images[start:start + batch_size])
            features.append(keras.ops.convert_to_numpy(run_layers(model.layers[:dense_index + 1], batch)))
    return np.concatenate(features)


def grad_cam(model, image, class_index):
    """Grad-CAM heatmap (0-1, image size) for one class: which regions pushed the model towards that class."""
    split  = last_conv_index(model)
    x      = keras.ops.convert_to_tensor(image[None])
    with torch.no_grad():
        conv_output = run_layers(model.layers[:split + 1], x)             # feature maps of the last conv layer
    conv_output = conv_output.detach().requires_grad_(True)
    with torch.enable_grad():
        probabilities = run_layers(model.layers[split + 1:], conv_output)
        probabilities[0, class_index].backward()

    weights = conv_output.grad.mean(dim=(1, 2), keepdim=True)              # importance of each feature map
    cam     = torch.relu((weights * conv_output).sum(dim=-1))[0]
    cam     = keras.ops.convert_to_numpy(cam.detach())
    cam     = cv2.resize(cam, image.shape[1::-1])
    return cam / cam.max() if cam.max() > 0 else cam


# ============================================================
# Plots
# ============================================================
def plot_image_rows(rows, title, save_name):
    """One row of images per group: rows = [(row title, images, captions), ...]."""
    fig, axes = plt.subplots(len(rows), images_per_grid, figsize=(2.2 * images_per_grid, 2.6 * len(rows)), squeeze=False)
    for r, (row_title, images, captions) in enumerate(rows):
        for c in range(images_per_grid):
            ax = axes[r, c]
            ax.set_xticks([])
            ax.set_yticks([])
            if c < len(images):
                ax.imshow(images[c], cmap="gray")
                ax.set_xlabel(captions[c], fontsize=8)
        axes[r, 0].set_ylabel(row_title, fontsize=10, fontweight="bold")
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    show_and_save(os.path.join(results_dir, save_name))


def plot_grad_cams(model, images, rows_df, title, save_name):
    """Image, and Grad-CAM for the predicted class (what the model saw) and for glioma (what it missed)."""
    n = min(images_per_grid, len(rows_df))
    if n == 0:
        print(f"    No images for: {title}")
        return
    fig, axes = plt.subplots(3, n, figsize=(2.2 * n, 7.5), squeeze=False)
    for c, (index, row) in enumerate(rows_df.head(n).iterrows()):
        image     = images[index]
        predicted = classes.index(row["predicted_label"])
        for r, (cam_class, label) in enumerate([(None, "MRI"), (predicted, "Predicted class"), (0, "Glioma")]):
            ax = axes[r, c]
            ax.imshow(image[..., 0], cmap="gray")
            if cam_class is not None:
                ax.imshow(grad_cam(model, image, cam_class), cmap="jet", alpha=0.4)
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(label, fontsize=10, fontweight="bold")
        axes[0, c].set_title(f"#{index}: {row['predicted_label']}\n({row[f'prob_' + row['predicted_label']]:.0%})", fontsize=8)
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    show_and_save(os.path.join(results_dir, save_name))


if __name__ == "__main__":
    # ============================================================
    # Step 1: Load Data, Model and Saved Test Predictions
    # ============================================================
    section("Step 1: Load Data, Model and Saved Test Predictions")

    train_images, train_labels = preprocess_dataset(training_folder_path)
    test_images,  test_labels  = preprocess_dataset(testing_folder_path)
    x_train, _ = normalize_and_encode(train_images, train_labels)
    x_test,  _ = normalize_and_encode(test_images,  test_labels)

    train_files = list_files(training_folder_path)
    test_files  = list_files(testing_folder_path)
    predictions = pd.read_csv(predictions_path, index_col="index")

    if len(test_files) != len(predictions) or (test_files["class"].values != predictions["true_label"].values).any():
        raise RuntimeError("Test files do not line up with the predictions CSV: rerun cnn_tuning.py on the same data.")

    model = keras.models.load_model(model_path)
    test  = pd.concat([test_files, predictions.drop(columns="true_label").reset_index(drop=True)], axis=1)
    test["split"]  = "Test"
    train_files["split"] = "Train"

    # groups to compare
    def group(row):
        if row["split"] == "Train":
            return f"Train {row['class']}"
        if row["class"] == "glioma":
            return "Test glioma (missed)" if not row["correct"] else "Test glioma (correct)"
        return f"Test {row['class']}"

    all_files = pd.concat([train_files, test], ignore_index=True)
    all_files["group"] = all_files.apply(group, axis=1)
    test["group"]      = test.apply(group, axis=1)
    order = ["Train glioma", "Test glioma (correct)", "Test glioma (missed)", "Train meningioma", "Test meningioma",
             "Train notumor", "Test notumor"]

    missed  = test[(test["class"] == "glioma") & ~test["correct"]]
    correct = test[(test["class"] == "glioma") & test["correct"]]
    show("Missed glioma test images by predicted class", missed["predicted_label"].value_counts().to_frame("Images"))

    # ============================================================
    # Step 2: Compare File Properties (is there a source shift?)
    # ============================================================
    section("Step 2: Compare File Properties")

    summary = (all_files[all_files["group"].isin(order)]
               .assign(is_rgb=lambda d: d["color_mode"] == "RGB", is_512=lambda d: (d["width"] == 512) & (d["height"] == 512))
               .groupby("group")
               .agg(Images=("file", "size"), RGB_files=("is_rgb", "mean"), Size_512x512=("is_512", "mean"),
                    Brightness=("brightness", "mean"), Contrast=("contrast", "mean"), Brain_fraction=("brain_fraction", "mean"))
               .reindex(order).round(3))
    summary.to_csv(os.path.join(results_dir, "file_properties_by_group.csv"))
    show("File properties by group (RGB / 512x512 / brain fraction are shares)", summary)
    print("    If 'Test glioma (missed)' looks closer to another class or differs from 'Train glioma',\n"
          "    the model is likely reacting to the image source instead of the tumor.")

    fig, axes = plt.subplots(1, 4, figsize=(22, 6))
    for ax, column in zip(axes, ["brightness", "contrast", "brain_fraction", "width"]):
        sns.boxplot(data=all_files[all_files["group"].isin(order)], x="group", y=column, order=order, ax=ax)
        ax.set_title(column.replace("_", " ").capitalize())
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=60)
    plt.suptitle("File Properties: Missed vs Correct Gliomas vs Training Images", fontsize=14)
    plt.tight_layout()
    show_and_save(os.path.join(results_dir, "file_properties_boxplots.png"))

    # ============================================================
    # Step 3: Look at the Images
    # ============================================================
    section("Step 3: Look at the Images")

    rng          = np.random.default_rng(SEED)
    pick         = lambda df: df.sample(min(images_per_grid, len(df)), random_state=SEED)
    train_glioma = np.flatnonzero(train_labels == 0)
    train_pick   = rng.choice(train_glioma, images_per_grid, replace=False)
    missed_pick, correct_pick = pick(missed), pick(correct)
    menin_pick   = rng.choice(np.flatnonzero(train_labels == 1), images_per_grid, replace=False)

    plot_image_rows([
        ("Train glioma",       train_images[train_pick], [train_files.loc[i, "color_mode"] for i in train_pick]),
        ("Test glioma\ncorrect", test_images[correct_pick.index], [f"#{i} {r.color_mode}" for i, r in correct_pick.iterrows()]),
        ("Test glioma\nmissed",  test_images[missed_pick.index],  [f"#{i} -> {r.predicted_label}" for i, r in missed_pick.iterrows()]),
        ("Train meningioma",   train_images[menin_pick], [train_files.loc[i, "color_mode"] for i in menin_pick]),
    ], "Training Gliomas vs Correct and Missed Test Gliomas", "image_comparison.png")

    # every missed glioma, so all of them can be checked by eye
    for start in range(0, len(missed), images_per_grid * 4):
        chunk = missed.iloc[start:start + images_per_grid * 4]
        rows  = [(f"Missed {start + r * images_per_grid + 1}+", test_images[part.index],
                  [f"#{i} -> {p.predicted_label[:5]} {p['prob_' + p.predicted_label]:.0%}" for i, p in part.iterrows()])
                 for r, part in enumerate([chunk.iloc[k:k + images_per_grid] for k in range(0, len(chunk), images_per_grid)])]
        plot_image_rows(rows, "All Missed Glioma Test Images (index -> predicted class, confidence)",
                        f"missed_gliomas_{start // (images_per_grid * 4) + 1}.png")

    missed.to_csv(os.path.join(results_dir, "missed_gliomas.csv"), index_label="index")
    print(f"    List of missed gliomas (file names, properties, probabilities) saved to {results_dir}")

    # ============================================================
    # Step 4: Grad-CAM (where is the model looking?)
    # ============================================================
    section("Step 4: Grad-CAM")

    plot_grad_cams(model, x_test, missed_pick, "Grad-CAM on Missed Gliomas", "grad_cam_missed.png")
    plot_grad_cams(model, x_test, correct_pick, "Grad-CAM on Correctly Classified Gliomas", "grad_cam_correct.png")
    print("    Red = regions that pushed the model towards that class.\n"
          "    Check whether the model looks at the tumor, or at the skull, background or image borders.")

    # ============================================================
    # Step 5: Feature Space (t-SNE of the last hidden layer)
    # ============================================================
    section("Step 5: Feature Space (t-SNE)")

    train_sample = rng.choice(len(x_train), min(2000, len(x_train)), replace=False)
    features = np.concatenate([extract_features(model, x_train[train_sample]), extract_features(model, x_test)])
    groups   = np.concatenate([[f"Train {classes[l]}" for l in train_labels[train_sample]], test["group"].values])

    embedding = TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED).fit_transform(features)
    tsne_df   = pd.DataFrame({"x": embedding[:, 0], "y": embedding[:, 1], "group": groups,
                              "split": ["Train"] * len(train_sample) + ["Test"] * len(test)})

    plt.figure(figsize=(12, 9))
    background = tsne_df[tsne_df["split"] == "Train"]
    sns.scatterplot(data=background, x="x", y="y", hue="group", s=10, alpha=0.25, palette="pastel")
    highlight = tsne_df[tsne_df["group"].isin(["Test glioma (correct)", "Test glioma (missed)"])]
    sns.scatterplot(data=highlight, x="x", y="y", hue="group", style="group", s=40,
                    palette={"Test glioma (correct)": "green", "Test glioma (missed)": "red"})
    plt.title("t-SNE of CNN Features: Test Gliomas on Top of Training Classes")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    show_and_save(os.path.join(results_dir, "tsne_features.png"))

    # nearest training neighbours: which training class do the missed gliomas resemble?
    train_features = features[:len(train_sample)]
    test_features  = features[len(train_sample):]
    train_norm = train_features / np.linalg.norm(train_features, axis=1, keepdims=True).clip(1e-8)
    test_norm  = test_features / np.linalg.norm(test_features, axis=1, keepdims=True).clip(1e-8)
    neighbours = np.argsort(-(test_norm @ train_norm.T), axis=1)[:, :5]
    neighbour_labels = train_labels[train_sample][neighbours]

    rows = []
    for name, df in [("Test glioma (correct)", correct), ("Test glioma (missed)", missed)]:
        if df.empty:
            continue
        counts = np.bincount(neighbour_labels[df.index].ravel(), minlength=len(classes)) / (5 * len(df))
        rows.append({"Group": name, **{f"Neighbours {c}": f"{v:.0%}" for c, v in zip(classes, counts)}})
    neighbours_df = pd.DataFrame(rows).set_index("Group")
    neighbours_df.to_csv(os.path.join(results_dir, "nearest_training_neighbours.csv"))
    show("Class of the 5 most similar training images (CNN features)", neighbours_df)
    print("    Missed gliomas whose neighbours are mostly meningioma / notumor look like those classes to the CNN:\n"
          "    the fix is more varied glioma examples (augmentation, normalization), not a bigger model.")