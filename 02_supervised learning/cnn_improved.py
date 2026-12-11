# -*- coding: utf-8 -*-
"""
This script retrains the tuned CNN with three fixes for the missed gliomas found by glioma_error_analysis.py.

The error analysis showed that the missed glioma test images come from a different image source than the training
gliomas (mostly RGB files, not 512x512, brighter and higher contrast), so the CNN used brightness / contrast as a
shortcut instead of the tumor itself. The fixes:
    1. Intensity normalization : grayscale + CLAHE + per-image percentile scaling -> every scan has the same brightness
                                 and contrast range, whatever source or scanner it comes from.
    2. Stronger augmentation   : random brightness, contrast, zoom and noise on top of rotation, shift and flip,
                                 so the CNN cannot rely on intensity differences.
    3. Source-aware validation : the validation split is stratified by class AND image source, so validation looks
                                 like the test set (the old split gave 95.8% validation but 91.2% test accuracy).
Training also uses label smoothing (less over-confident predictions) and a cosine learning rate schedule.

The CNN architecture is the best one found by cnn_tuning.py (best_hyperparameters.json), so any change in
the results comes from the data pipeline, not from a different model.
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
import json

import cv2
import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from keras.layers import (BatchNormalization, Conv2D, Dense, Dropout, GaussianNoise, GlobalAveragePooling2D, Input,
                          MaxPooling2D, RandomBrightness, RandomContrast, RandomFlip, RandomRotation,
                          RandomTranslation, RandomZoom)
from keras.models import Sequential
from PIL import Image
from sklearn.metrics import recall_score
from sklearn.model_selection import train_test_split

from data_exploration import SEED, classes, section, show, testing_folder_path, training_folder_path
from model_utils import ModelTrainer, balanced_class_weights, show_and_save
from preprocessing import preprocess_dataset

# ============================================================
# Configuration
# ============================================================
image_size      = (128, 128)  # same as the tuned CNN; try (224, 224) for more detail (slower)
batch_size      = 32
no_epochs       = 50          # more epochs: stronger augmentation makes training slower to converge
patience        = 8
label_smoothing = 0.1         # 0 = off
use_clahe       = True        # local contrast equalization before the percentile scaling
glioma_boost    = 1.0         # extra loss weight for glioma (try 1.5 if glioma recall is still low)

hyperparameters_path = os.path.join(_here, "results", "cnn_tuning", "best_hyperparameters.json")
old_predictions_path = os.path.join(_here, "results", "cnn_tuning", "tuned_cnn_test_predictions.csv")
results_dir          = os.path.join(_here, "results", "cnn_improved")

keras.utils.set_random_seed(SEED)
os.makedirs(results_dir, exist_ok=True)


# ============================================================
# Fix 1: Intensity Normalization
# ============================================================
def normalize_intensity(images, clahe=use_clahe):
    """RGB uint8 images -> 1-channel float32 in [0, 1] with the same brightness / contrast range for every scan.
    1. Grayscale        : 98% of the scans are gray already; RGB files only differ in how they were saved.
    2. CLAHE (optional) : equalizes contrast locally (8x8 tiles), so faint tumor borders stand out in every source.
    3. Percentile scale : the 1st-99th percentile of the brain pixels is mapped to 0-1, which removes the
                          brightness / contrast differences between sources (one bright pixel cannot stretch the range)."""
    equalizer = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    output = np.empty((len(images), *images.shape[1:3], 1), dtype=np.float32)

    for i, img in enumerate(images):
        gray  = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        brain = gray > 15                                               # ignore the black background
        if clahe:
            gray = equalizer.apply(gray)
        pixels    = gray[brain] if brain.sum() > 100 else gray.ravel()
        low, high = np.percentile(pixels, (1, 99))
        output[i, ..., 0] = np.clip((gray.astype(np.float32) - low) / max(high - low, 1.0), 0, 1)
    return output


# ============================================================
# Fix 2: Stronger Data Augmentation
# ============================================================
def strong_augmentation():
    """Geometry (as before, a bit stronger) + intensity changes that imitate different scanners and sources.
    All layers are active during training only; evaluation and prediction see the original images."""
    return keras.Sequential([
        RandomFlip("horizontal"),
        RandomRotation(15 / 360, fill_mode="constant", fill_value=0.0),               # +/- 15 degrees, black fill like the background
        RandomTranslation(0.10, 0.10, fill_mode="constant", fill_value=0.0),          # +/- 10% shift
        RandomZoom(0.15, fill_mode="constant", fill_value=0.0),                       # +/- 15% zoom (tumor and head size)
        RandomContrast(0.3, value_range=(0.0, 1.0)),                                  # contrast x 0.7 - 1.3
        RandomBrightness(0.2, value_range=(0.0, 1.0)),                                # brightness +/- 20%
        GaussianNoise(0.02),                                                          # scanner noise
    ], name="strong_augmentation")


# ============================================================
# Fix 3: Image Source of Each File (for the validation split and the results by source)
# ============================================================
def image_sources(dataset_path):
    """One source label per image kept by preprocess_dataset (same order): '512 gray', 'other RGB', ...
    File size and color mode identify the original dataset (figshare / SARTAJ / Br35H) well enough."""
    sources, seen = [], set()
    for folder in classes:
        for filename in sorted(os.listdir(os.path.join(dataset_path, folder))):
            path = os.path.join(dataset_path, folder, filename)
            with open(path, "rb") as file:
                md5 = hashlib.md5(file.read()).hexdigest()
            if md5 in seen:                                             # duplicate: skipped by preprocess_dataset too
                continue
            seen.add(md5)
            if cv2.imread(path) is None:                                # unreadable: skipped by preprocess_dataset too
                continue
            with Image.open(path) as img:
                size = "512" if img.size == (512, 512) else "other"
                mode = "RGB" if img.mode in ("RGB", "RGBA", "P") else "gray"
            sources.append(f"{size} {mode}")
    return np.array(sources)


def stratify_keys(labels, sources, min_count=10):
    """Class + source for each image; rare combinations fall back to the class alone (train_test_split needs >= 2)."""
    keys   = np.array([f"{classes[l]} | {s}" for l, s in zip(labels, sources)])
    counts = pd.Series(keys).value_counts()
    return np.array([k if counts[k] >= min_count else k.split(" | ")[0] for k in keys])


# ============================================================
# Build the Tuned CNN Architecture from best_hyperparameters.json
# ============================================================
def build_cnn(hp, input_shape, num_classes):
    """Same layers as build_cnn_architecture in cnn_tuning.py, but with the new augmentation and a 1-channel input."""
    model = Sequential(name="Improved_CNN")
    model.add(Input(shape=input_shape))
    model.add(strong_augmentation())

    for i in range(int(hp["conv_blocks"])):
        filters, kernel = int(hp[f"filters_{i}"]), int(hp[f"kernel_{i}"])
        model.add(Conv2D(filters, kernel_size=(kernel, kernel), activation="relu", padding="same"))
        if hp["architecture"] == "double_conv":
            model.add(Conv2D(filters, kernel_size=(3, 3), activation="relu", padding="same"))
        if hp["architecture"] == "batch_norm":
            model.add(BatchNormalization())
        model.add(MaxPooling2D(pool_size=(2, 2)))
        if hp[f"conv_dropout_{i}"] > 0:
            model.add(Dropout(hp[f"conv_dropout_{i}"]))

    model.add(GlobalAveragePooling2D())
    model.add(Dense(int(hp["dense_units_0"]), activation="relu"))
    model.add(Dropout(hp["dense_dropout_0"]))
    model.add(Dense(num_classes, activation="softmax"))
    return model


def make_optimizer(name, learning_rate, steps):
    """Cosine decay: starts at the tuned learning rate and slowly lowers it, which helps the last epochs."""
    schedule = keras.optimizers.schedules.CosineDecay(learning_rate, decay_steps=steps, alpha=0.05)
    return keras.optimizers.Adam(schedule) if name == "adam" else keras.optimizers.RMSprop(schedule)


# ============================================================
# Plots
# ============================================================
def plot_normalization(before, after, captions, save_path):
    """Original preprocessed image (top) vs normalized image (bottom)."""
    fig, axes = plt.subplots(2, len(before), figsize=(2.3 * len(before), 5.2))
    for c in range(len(before)):
        axes[0, c].imshow(before[c])
        axes[1, c].imshow(after[c, ..., 0], cmap="gray", vmin=0, vmax=1)
        axes[0, c].set_title(captions[c], fontsize=8)
        for ax in axes[:, c]:
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_ylabel("Before", fontsize=11, fontweight="bold")
    axes[1, 0].set_ylabel("After", fontsize=11, fontweight="bold")
    fig.suptitle("Intensity Normalization (grayscale + CLAHE + percentile scaling)", fontsize=14)
    plt.tight_layout()
    show_and_save(save_path)


def plot_augmentation(images, save_path, copies=6):
    """The same training image passed through the augmentation several times."""
    augment = strong_augmentation()
    fig, axes = plt.subplots(len(images), copies + 1, figsize=(2.2 * (copies + 1), 2.3 * len(images)))
    for r, image in enumerate(images):
        axes[r, 0].imshow(image[..., 0], cmap="gray", vmin=0, vmax=1)
        axes[r, 0].set_title("Original" if r == 0 else "", fontsize=9)
        for c in range(1, copies + 1):
            augmented = keras.ops.convert_to_numpy(augment(keras.ops.convert_to_tensor(image[None]), training=True))[0, ..., 0]
            axes[r, c].imshow(augmented, cmap="gray", vmin=0, vmax=1)
            axes[r, c].set_title("Augmented" if r == 0 else "", fontsize=9)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Strong Data Augmentation Examples", fontsize=14)
    plt.tight_layout()
    show_and_save(save_path)


def brain_stats(images, groups, order):
    """Mean brightness and contrast of the brain pixels per group (works for uint8 RGB and float 1-channel)."""
    rows = []
    for name in order:
        values = images[groups == name]
        if values.dtype == np.uint8:
            values = values[..., :1].astype(np.float32) / 255
        means = [v[v > 0.06].mean() if (v > 0.06).sum() else 0 for v in values]
        stds  = [v[v > 0.06].std()  if (v > 0.06).sum() else 0 for v in values]
        rows.append({"Group": name, "Images": len(values), "Brightness": np.mean(means), "Contrast": np.mean(stds)})
    return pd.DataFrame(rows).set_index("Group").round(3)


if __name__ == "__main__":
    # ============================================================
    # Step 1: Load, Preprocess and Normalize the Dataset
    # ============================================================
    section("Step 1: Load, Preprocess and Normalize the Dataset")

    train_images, train_labels = preprocess_dataset(training_folder_path, size=image_size)     # crop and resize (as before)
    test_images,  test_labels  = preprocess_dataset(testing_folder_path,  size=image_size)
    train_sources = image_sources(training_folder_path)
    test_sources  = image_sources(testing_folder_path)

    if len(train_sources) != len(train_images) or len(test_sources) != len(test_images):
        raise RuntimeError("Source list does not line up with the preprocessed images.")

    x_train_full = normalize_intensity(train_images)
    x_test       = normalize_intensity(test_images)
    y_train_full = keras.utils.to_categorical(train_labels, len(classes))
    y_test       = keras.utils.to_categorical(test_labels,  len(classes))

    show("Image sources per class (Training / Testing)", pd.concat({
        "Training": pd.crosstab(np.array(classes)[train_labels], train_sources),
        "Testing":  pd.crosstab(np.array(classes)[test_labels],  test_sources)}, axis=1).fillna(0).astype(int))

    # does normalization remove the brightness / contrast gap? (the missed gliomas were the "other" source)
    groups = np.concatenate([[f"Train {classes[l]}" for l in train_labels],
                             [f"Test {classes[l]} ({'512' if s.startswith('512') else 'other'})"
                              for l, s in zip(test_labels, test_sources)]])
    order  = ["Train glioma", "Test glioma (512)", "Test glioma (other)", "Train meningioma", "Train notumor", "Train pituitary"]
    stats  = pd.concat({"Before": brain_stats(np.concatenate([train_images, test_images]), groups, order),
                        "After":  brain_stats(np.concatenate([x_train_full, x_test]), groups, order)}, axis=1)
    stats.to_csv(os.path.join(results_dir, "normalization_brightness_contrast.csv"))
    show("Brain brightness / contrast before vs after normalization (0-1 scale)", stats)
    print("    After normalization the groups should be much closer: brightness and contrast no longer give away the source.")

    # before / after examples: one image per class + test gliomas from both sources
    examples = ([np.flatnonzero(train_labels == c)[0] for c in range(len(classes))])
    glioma_512   = np.flatnonzero((test_labels == 0) & np.char.startswith(test_sources, "512"))[:2]
    glioma_other = np.flatnonzero((test_labels == 0) & np.char.startswith(test_sources, "other"))[:2]
    plot_normalization(np.concatenate([train_images[examples], test_images[glioma_512], test_images[glioma_other]]),
                       np.concatenate([x_train_full[examples], x_test[glioma_512], x_test[glioma_other]]),
                       [f"Train {classes[c]}" for c in range(len(classes))]
                       + ["Test glioma 512"] * len(glioma_512) + ["Test glioma other"] * len(glioma_other),
                       os.path.join(results_dir, "normalization_before_after.png"))

    # ============================================================
    # Step 2: Source-Aware Training / Validation Split
    # ============================================================
    section("Step 2: Source-Aware Training / Validation Split")

    keys = stratify_keys(train_labels, train_sources)
    x_train, x_val, y_train, y_val, src_train, src_val = train_test_split(
        x_train_full, y_train_full, train_sources, test_size=0.20, stratify=keys, random_state=SEED)

    show("Dataset splits", pd.DataFrame({
        "Images": [len(x_train), len(x_val), len(x_test)],
        "Image shape": [x_train.shape[1:], x_val.shape[1:], x_test.shape[1:]],
        "Share '512' source": [np.char.startswith(s, "512").mean().round(3) for s in (src_train, src_val, test_sources)]},
        index=["Training", "Validation", "Testing"]))

    plot_augmentation(x_train[:4], os.path.join(results_dir, "augmentation_examples.png"))

    # ============================================================
    # Step 3: Build and Train the Improved CNN
    # ============================================================
    section("Step 3: Build and Train the Improved CNN")

    with open(hyperparameters_path, encoding="utf-8") as file:
        hp = json.load(file)
    show("Architecture (from cnn_tuning best_hyperparameters.json)",
         pd.DataFrame({"Value": pd.Series(hp, dtype=object)}))

    model     = build_cnn(hp, input_shape=x_train.shape[1:], num_classes=len(classes))
    steps     = int(np.ceil(len(x_train) / batch_size)) * no_epochs
    optimizer = make_optimizer(hp["optimizer"], hp["learning_rate"], steps)
    loss      = keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)

    class_weight = balanced_class_weights(y_train)
    class_weight[0] *= glioma_boost                                     # optional extra weight for glioma
    show("Class weights", pd.DataFrame({"Weight": class_weight.values()}, index=classes))

    trainer = ModelTrainer(model, "Improved CNN",
                           x_train, y_train,
                           x_val,   y_val,
                           x_test,  y_test,
                           class_names=classes, optimizer=optimizer, loss_function=loss,
                           class_weight=class_weight, batch_size=batch_size, no_epochs=no_epochs, patience=patience,
                           display_images=x_test[..., 0], results_dir=results_dir, verbosity=2)
    trainer.train()
    score, predictions = trainer.evaluate()

    # ============================================================
    # Step 4: Compare with the Tuned CNN
    # ============================================================
    section("Step 4: Compare with the Tuned CNN")

    # test-time augmentation: average the prediction of the image and its mirror image
    flipped     = trainer.model.predict(np.ascontiguousarray(x_test[:, :, ::-1, :]), verbose=0)
    tta         = (predictions + flipped) / 2
    true_idx    = np.argmax(y_test, axis=1)
    improved    = np.argmax(predictions, axis=1)
    improved_tt = np.argmax(tta, axis=1)

    rows = {}
    if os.path.exists(old_predictions_path):
        old = pd.read_csv(old_predictions_path, index_col="index")
        rows["Tuned CNN (before)"] = [classes.index(p) for p in old["predicted_label"]]
    rows["Improved CNN"]             = improved
    rows["Improved CNN + flip TTA"]  = improved_tt

    glioma_other = (true_idx == 0) & np.char.startswith(test_sources, "other")
    comparison = pd.DataFrame({
        name: {"Test accuracy": (np.asarray(pred) == true_idx).mean(),
               **{f"Recall {c}": r for c, r in zip(classes, recall_score(true_idx, pred, average=None))},
               "Recall glioma ('other' source)": (np.asarray(pred)[glioma_other] == 0).mean()}
        for name, pred in rows.items()}).T.round(3)
    comparison.to_csv(os.path.join(results_dir, "comparison_with_tuned_cnn.csv"))
    show("Tuned CNN vs Improved CNN (test data)", comparison)
    print("    'Recall glioma (other source)' is the group the tuned CNN missed most: it shows whether the fixes worked.")