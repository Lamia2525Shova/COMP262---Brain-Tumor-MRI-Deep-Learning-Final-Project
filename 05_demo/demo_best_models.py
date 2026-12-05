# -*- coding: utf-8 -*-
"""
@author: Haripriya Gounalan
Live demo of our best model in each approach - loads the saved models, no training:
  Step 1 - Load the dataset: images per class (Training / Testing folders)
  Step 2 - Preprocessing: steps, removed duplicates, class distribution after the 80/20 split, before / after images
  Step 3 - Best supervised model: tuned CNN (Keras Tuner Hyperband)
  Step 4 - Best unsupervised model: tuned ResNet50 128 features -> conv autoencoder -> Gaussian Mixture
  Step 5 - Best state-of-the-art model: ResNet50 224x224 fine-tuned (Keras Tuner random search)
  Step 6 - Comparison: train / validation / test metrics, confusion matrices, predictions and training curves side by side
Run (from the project folder):  python -u "05_demo/demo_best_models.py"
"""

import glob
import json
import os
import sys
import time

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
from demo_utils import (CNN_DIR, MODEL_COLORS, MODEL_NAMES, PROJECT_ROOT, RESNET_DIR, RESULTS_DIR, UNSUP_DIR, UNSUP_SOURCE,
                        crop_rectangle, load_dataset, load_models, predict)

import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import adjusted_rand_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from data_exploration import SEED, classes, section, show, testing_folder_path, training_folder_path
from model_utils import show_and_save

SPLIT_COLORS = {"Train": "#2A9D8F", "Validation": "#E9C46A", "Test": "#E76F51"}
METRIC_COLORS = {"Train accuracy": "#2A9D8F", "Validation accuracy": "#E9C46A", "Validation macro F1": "#F4A261",
                 "Test accuracy": "#E76F51"}

resnet_search_space = pd.DataFrame({"Values tried": [
    "1e-5, 5e-5, 1e-4", "conv5 (last block), conv4 + conv5 (last two blocks)", "0.2, 0.3, 0.4, 0.5",
    "Adam, AdamW (weight decay 1e-4), RMSprop", "8, 16"]},
    index=["Learning rate", "Unfrozen ResNet50 blocks", "Dropout", "Optimizer", "Batch size"])

cnn_search_space = pd.DataFrame({"Values tried": [
    "standard, double conv, batch normalization", "4 to 6", "first block 32 or 64; later blocks 64, 128 or 256",
    "3 or 5", "0.0 to 0.3 per block", "128, 256, 512 units, dropout 0.2 to 0.4", "Adam, RMSprop", "5e-4, 1e-3"]},
    index=["Architecture", "Conv blocks", "Filters", "Kernel size", "Conv dropout", "Dense layer", "Optimizer",
           "Learning rate"])


# ============================================================
# Plot Helpers
# ============================================================
def grouped_bars(table, colors, title, ylabel, save_name, percent=False):
    """Grouped bar chart (rows of the table = groups on the x axis, columns = bars) with the value on each bar."""
    fig, ax = plt.subplots(figsize=(max(8, 2.6 * len(table)), 4.8))
    width = 0.8 / len(table.columns)
    x = np.arange(len(table))
    for k, column in enumerate(table.columns):
        bars = ax.bar(x + (k - (len(table.columns) - 1) / 2) * width, table[column], width,
                      color=colors[column], label=column)
        ax.bar_label(bars, labels=[f"{v:.1%}" if percent else f"{v:,.0f}" for v in table[column]], fontsize=8, padding=2)
    ax.set_xticks(x, table.index)
    ax.set(title=title, ylabel=ylabel)
    if percent:
        ax.set_ylim(0, 1.08)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y", color="#E5E5E5")
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=False, loc="upper left" if not percent else "lower left")
    plt.tight_layout()
    show_and_save(os.path.join(RESULTS_DIR, save_name))


def plot_before_after(dataset_path, processed, labels):
    """Original image (dashed box = region kept by the crop) vs the preprocessed 224x224 image, one per class."""
    fig, axes = plt.subplots(2, len(classes), figsize=(13, 7))
    for i, folder in enumerate(classes):
        filename = sorted(os.listdir(os.path.join(dataset_path, folder)))[0]
        original = cv2.imread(os.path.join(dataset_path, folder, filename))
        x, y, w, h = crop_rectangle(original)
        image = processed[np.flatnonzero(labels == i)[0]]
        axes[0, i].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
        axes[0, i].add_patch(patches.Rectangle((x, y), w, h, fill=False, edgecolor="#2A9D8F", linewidth=2, linestyle="--"))
        axes[0, i].set_title(folder.capitalize(), fontsize=13, fontweight="bold")
        axes[0, i].set_xlabel(f"{original.shape[1]} x {original.shape[0]} px", fontsize=9)
        axes[1, i].imshow(image)
        axes[1, i].set_xlabel(f"{image.shape[1]} x {image.shape[0]} px", fontsize=9)
        for ax in axes[:, i]:
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_ylabel("Original", fontsize=12, fontweight="bold")
    axes[1, 0].set_ylabel("Preprocessed", fontsize=12, fontweight="bold")
    fig.suptitle("Before vs After Preprocessing (dashed box = region kept by the crop)", fontsize=15, fontweight="bold")
    plt.tight_layout()
    show_and_save(os.path.join(RESULTS_DIR, "before_after_preprocessing.png"))


def plot_confusion_side_by_side(labels, predictions):
    """One confusion matrix per model: count and % of each true class."""
    fig, axes = plt.subplots(1, len(predictions), figsize=(6.2 * len(predictions), 5.4))
    axes = np.atleast_1d(axes)
    for ax, (key, predicted) in zip(axes, predictions.items()):
        matrix = confusion_matrix(labels, predicted, labels=range(len(classes)))
        percent = matrix / matrix.sum(1, keepdims=True)
        annot = np.array([[f"{c}\n{p:.1%}" for c, p in zip(row_c, row_p)] for row_c, row_p in zip(matrix, percent)])
        sns.heatmap(percent, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False, ax=ax,
                    xticklabels=classes, yticklabels=classes, annot_kws={"fontsize": 10})
        ax.set(xlabel="Predicted label", ylabel="True label")
        ax.set_title(f"{MODEL_NAMES[key]}\ntest accuracy {(predicted == labels).mean():.2%}",
                     fontsize=12, fontweight="bold", color=MODEL_COLORS[key])
        plt.setp(ax.get_yticklabels(), rotation=0)
    fig.suptitle("Test Confusion Matrices (rows: true class, % of each true class)", fontsize=15, fontweight="bold")
    plt.tight_layout()
    show_and_save(os.path.join(RESULTS_DIR, "confusion_matrices_side_by_side.png"))


def plot_predictions_side_by_side(images, labels, predictions, samples):
    """The same test images with the prediction of every model (green = correct, red = wrong)."""
    fig, axes = plt.subplots(1, len(samples), figsize=(2.6 * len(samples), 4.6))
    for ax, i in zip(axes, samples):
        ax.imshow(images[i])
        ax.set_title(f"True: {classes[labels[i]]}", fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for k, (key, predicted) in enumerate(predictions.items()):
            short = {"cnn": "CNN", "unsupervised": "Unsup.", "resnet": "ResNet50"}[key]
            ax.text(0.5, -0.08 - 0.13 * k, f"{short}: {classes[predicted[i]]}", transform=ax.transAxes, ha="center",
                    va="top", fontsize=9, color="#1E8449" if predicted[i] == labels[i] else "#C0392B", fontweight="bold")
    fig.suptitle("Predictions of the Three Models on the Same Test Images (green = correct, red = wrong)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.3)
    show_and_save(os.path.join(RESULTS_DIR, "predictions_side_by_side.png"))


def hyperband_history(tuner_dir, trial_id):
    """Epoch history of a Hyperband trial, joined with the trials it continued from (tuner/trial_id)."""
    frames = []
    while trial_id:
        trial_dir = os.path.join(tuner_dir, f"trial_{trial_id}")
        frames.insert(0, pd.read_csv(os.path.join(trial_dir, "history.csv")))
        trial_id = json.load(open(os.path.join(trial_dir, "trial.json")))["hyperparameters"]["values"].get("tuner/trial_id")
    return pd.concat(frames, ignore_index=True)


def autoencoder_history():
    """Autoencoder reconstruction loss per epoch (saved by unsupervised_clustering.py)."""
    csv = os.path.join(UNSUP_DIR, f"{UNSUP_SOURCE}_autoencoder_history.csv")
    return pd.read_csv(csv) if os.path.exists(csv) else None


def plot_training_curves(histories):
    """Training vs validation accuracy (top) and loss (bottom), one column per model."""
    fig, axes = plt.subplots(2, len(histories), figsize=(6 * len(histories), 8))
    axes = axes.reshape(2, -1)
    for col, (key, (history, note)) in enumerate(histories.items()):
        top, bottom = axes[0, col], axes[1, col]
        top.set_title(f"{MODEL_NAMES[key]}\n{note}", fontsize=11, fontweight="bold", color=MODEL_COLORS[key])
        if history is None:
            for ax in (top, bottom):
                ax.text(0.5, 0.5, "history not available", ha="center", va="center", transform=ax.transAxes)
                ax.set_axis_off()
            continue
        epochs = np.arange(1, len(history) + 1)
        if "accuracy" in history:
            top.plot(epochs, history["accuracy"], marker="o", ms=3, label="Training", color="#2A9D8F")
            top.plot(epochs, history["val_accuracy"], marker="o", ms=3, label="Validation", color="#E76F51")
            top.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
            top.set(ylabel="Accuracy")
            top.legend(frameon=False)
        else:
            top.text(0.5, 0.5, "no accuracy: trained only to\nreconstruct its input (no labels)",
                     ha="center", va="center", transform=top.transAxes, fontsize=11)
            top.set_xticks([])
            top.set_yticks([])
        bottom.plot(epochs, history["loss"], marker="o", ms=3, label="Training", color="#2A9D8F")
        bottom.plot(epochs, history["val_loss"], marker="o", ms=3, label="Validation", color="#E76F51")
        best = int(np.argmin(history["val_loss"]))
        bottom.axvline(best + 1, color="#888888", linestyle="--", linewidth=1)
        bottom.set(xlabel="Epoch", ylabel="MSE loss" if key == "unsupervised" else "Cross-entropy loss")
        bottom.legend(frameon=False, title=f"best epoch {best + 1}")
        for ax in (top, bottom):
            ax.grid(color="#EEEEEE")
    fig.suptitle("Training vs Validation Curves of the Best Models", fontsize=15, fontweight="bold")
    plt.tight_layout()
    show_and_save(os.path.join(RESULTS_DIR, "training_curves_side_by_side.png"))


def split_metrics(predicted, labels, idx_train, idx_val):
    return {"Train accuracy": (predicted["train"] == labels["train"][idx_train]).mean(),
            "Validation accuracy": (predicted["val"] == labels["train"][idx_val]).mean(),
            "Validation macro F1": f1_score(labels["train"][idx_val], predicted["val"], average="macro"),
            "Test accuracy": (predicted["test"] == labels["test"]).mean(),
            "Test macro F1": f1_score(labels["test"], predicted["test"], average="macro")}


if __name__ == "__main__":
    start = time.time()

    # ============================================================
    # Step 1: Load the Dataset
    # ============================================================
    section("Step 1: Load the Dataset (Kaggle Brain Tumor MRI)")
    raw = pd.DataFrame({split: {c: len(os.listdir(os.path.join(path, c))) for c in classes}
                        for split, path in [("Train", training_folder_path), ("Test", testing_folder_path)]})
    show("Image files per class (before preprocessing)", pd.concat([raw, raw.sum().to_frame("Total").T]))
    grouped_bars(raw, SPLIT_COLORS, f"Images per class before preprocessing (Train {raw['Train'].sum():,}, "
                 f"Test {raw['Test'].sum():,})", "Number of images", "class_distribution_raw.png")

    # ============================================================
    # Step 2: Preprocessing
    # ============================================================
    section("Step 2: Preprocessing")
    print("    1. Duplicates        : MD5 fingerprint      -> byte-for-byte identical files removed")
    print("    2. Mixed color modes : cv2.imread()         -> every file becomes 3-channel")
    print("    3. BGR channel order : cv2.cvtColor()       -> RGB")
    print("    4. Black margins     : crop_img()           -> cropped to the brain region")
    print("    5. Different sizes   : cv2.resize()         -> 128 x 128 (CNN) or 224 x 224 (ResNet50)")
    print("    6. Pixel scaling     : / 255 (CNN) or preprocess_input() (ResNet50's ImageNet scaling)")
    print("    7. Split             : stratified 80 / 20 train / validation split of the training images (seed 42)")
    train_128, train_224, train_labels, removed_train = load_dataset(training_folder_path)
    test_128,  test_224,  test_labels,  removed_test  = load_dataset(testing_folder_path)

    show("Duplicate files removed per class", pd.DataFrame({
        "Train": removed_train["Class"].value_counts().reindex(classes, fill_value=0),
        "Test": removed_test["Class"].value_counts().reindex(classes, fill_value=0)})
        .pipe(lambda df: pd.concat([df, df.sum().to_frame("Total").T])))
    removed_train.to_csv(os.path.join(RESULTS_DIR, "removed_duplicate_train_images.csv"), index=False)
    print(f"\n    Removed training images ({len(removed_train)}; also saved to removed_duplicate_train_images.csv):")
    for _, row in removed_train.iterrows():
        print(f"      {row['Class']}/{row['Removed file']:<22} copy of {row['Copy of']}")

    idx_train, idx_val = train_test_split(np.arange(len(train_labels)), test_size=0.20, stratify=train_labels,
                                          random_state=SEED)                       # same split as every training script
    after = pd.DataFrame({"Train": np.bincount(train_labels[idx_train], minlength=len(classes)),
                          "Validation": np.bincount(train_labels[idx_val], minlength=len(classes)),
                          "Test": np.bincount(test_labels, minlength=len(classes))}, index=classes)
    show("Images per class after preprocessing and the 80/20 split", pd.concat([after, after.sum().to_frame("Total").T]))
    grouped_bars(after, SPLIT_COLORS, f"Images per class after preprocessing and stratified 80/20 split "
                 f"(Train {after['Train'].sum():,}, Validation {after['Validation'].sum():,}, Test {after['Test'].sum():,})",
                 "Number of images", "class_distribution_after_preprocessing.png")
    plot_before_after(testing_folder_path, test_224, test_labels)

    # ============================================================
    # Load the saved best models and predict on train, validation and test images
    # ============================================================
    section("Loading the saved best models and predicting (no training)")
    labels = {"train": train_labels, "test": test_labels}
    scores_file = os.path.join(RESULTS_DIR, "model_scores.npz")
    saved = dict(np.load(scores_file)) if os.path.exists(scores_file) else {}
    unsup_id = f"{UNSUP_SOURCE}_128"                     # which unsupervised model the saved scores belong to
    if ("resnet_train_all" in saved and len(saved["resnet_train_all"]) == len(train_labels)
            and str(saved.get("unsupervised_model", "")) == unsup_id and "--recompute" not in sys.argv):
        # predictions of an earlier run of this script (same saved models): the demo then takes about a minute
        print("    Using the saved predictions of the best models (05_demo/results/model_scores.npz)")
        print('    To predict all images again:  python -u "05_demo/demo_best_models.py" --recompute')
        models = None
        keys = [k for k in ("cnn", "unsupervised", "resnet") if f"{k}_test" in saved]
        def from_saved(key, split):
            scores, kind = saved[f"{key}_{split}"], str(saved[f"{key}_kind"])
            return (scores.argmax(1) if kind == "probability" else scores.argmin(1), scores, kind)
        train_pred = {k: from_saved(k, "train_all") for k in keys}
        test_pred  = {k: from_saved(k, "test") for k in keys}
    else:
        models = load_models()
        print(f"    Predicting {len(train_labels):,} training + {len(test_labels):,} test images "
              "(once; later runs reuse the saved predictions)")
        t0 = time.time()
        train_pred = predict(models, train_128, train_224, verbose=True)
        test_pred  = predict(models, test_128, test_224, verbose=True)
        print(f"    Done in {time.time() - t0:.0f} s")
        # class scores of each model: reused by the next runs and by the app (confusion matrix, ROC, report)
        np.savez(scores_file, test_labels=test_labels, train_labels_all=train_labels,
                 train_labels=train_labels[idx_train],
                 **{f"{key}_test": test_pred[key][1] for key in test_pred},
                 **{f"{key}_train_all": train_pred[key][1] for key in train_pred},
                 **{f"{key}_train": train_pred[key][1][idx_train] for key in train_pred},
                 **{f"{key}_kind": test_pred[key][2] for key in test_pred}, unsupervised_model=unsup_id)
    predicted  = {key: {"train": train_pred[key][0][idx_train], "val": train_pred[key][0][idx_val],
                        "test": test_pred[key][0]} for key in test_pred}
    metrics = {key: split_metrics(predicted[key], labels, idx_train, idx_val) for key in predicted}

    def show_report(key):
        m = metrics[key]
        print(f"\n    Train accuracy {m['Train accuracy']:.2%} | Validation accuracy {m['Validation accuracy']:.2%} | "
              f"Validation macro F1 {m['Validation macro F1']:.4f} | Test accuracy {m['Test accuracy']:.2%} | "
              f"Test macro F1 {m['Test macro F1']:.4f}")
        print(classification_report(test_labels, predicted[key]["test"], target_names=classes, digits=3))

    # ============================================================
    # Step 3: Best Supervised Model - Tuned CNN
    # ============================================================
    section("Step 3: Best Supervised Model - Tuned CNN (128 x 128)")
    cnn_trials = pd.read_csv(os.path.join(CNN_DIR, "keras_tuner_results.csv"), dtype={"Trial ID": str})
    show(f"Hyperband search space ({len(cnn_trials)} trials)", cnn_search_space)
    best = json.load(open(os.path.join(CNN_DIR, "best_hyperparameters.json")))
    blocks = [f"{best[f'filters_{i}']} filters {best[f'kernel_{i}']}x{best[f'kernel_{i}']}, dropout {best[f'conv_dropout_{i}']:.1f}"
              for i in range(best["conv_blocks"])]
    show("Best CNN settings (lowest validation loss)", pd.DataFrame({"Value": [
        best["architecture"], best["conv_blocks"], *blocks,
        f"{best['dense_units_0']} units, dropout {best['dense_dropout_0']:.1f}", best["optimizer"], best["learning_rate"]]},
        index=["Architecture", "Conv blocks", *[f"  block {i + 1}" for i in range(len(blocks))],
               "Dense layer", "Optimizer", "Learning rate"]))
    show_report("cnn")

    # ============================================================
    # Step 4: Best Unsupervised Model
    # ============================================================
    section("Step 4: Best Unsupervised Model - tuned ResNet50 128 features + conv autoencoder + Gaussian Mixture")
    if "unsupervised" in predicted:
        params = np.load(os.path.join(UNSUP_DIR, f"{UNSUP_SOURCE}_clustering.npz"))
        print("    Best of the four unsupervised experiments (chosen by validation macro F1): our tuned ResNet50 128,")
        print("    used frozen -> 4x4x2048 feature maps -> conv autoencoder (32-dim code)")
        print(f"    -> {params['method_name']} clustering into 4 groups (no labels);")
        print("    labels are used only to name the clusters (Hungarian matching on the training split) and to evaluate")
        print(f"    Adjusted Rand Index (test): {adjusted_rand_score(test_labels, predicted['unsupervised']['test']):.4f}")
        tumor = test_labels != classes.index("notumor")
        print(f"    Tumor vs no tumor (test): {((predicted['unsupervised']['test'] != classes.index('notumor')) == tumor).mean():.2%} correct")
        show_report("unsupervised")
    else:
        print(f"    Saved unsupervised model not found in {UNSUP_DIR}")
        print('    Run once:  python -u "03_unsupervised_learning/unsupervised_clustering.py"')

    # ============================================================
    # Step 5: Best State-of-the-Art Model - ResNet50 224 Fine-Tuned
    # ============================================================
    section("Step 5: Best State-of-the-Art Model - ResNet50 224 x 224, fine-tuned (Keras Tuner random search)")
    print("    Stage 1 (feature extraction): ResNet50 frozen, new head trained with Adam 1e-3, up to 10 epochs")
    print("    Stage 2 (fine-tuning)       : searched below; up to 20 epochs, early stopping (patience 5),")
    print("                                  learning rate halved when validation loss stalls, balanced class weights")
    show("Search space (144 combinations, 20 sampled)", resnet_search_space)
    trials = pd.read_csv(os.path.join(RESNET_DIR, "keras_tuner_results.csv"), dtype={"Trial ID": str})
    trials = trials.sort_values("Val_Loss").reset_index(drop=True)
    trials.index = trials.index + 1
    trials["Val_Accuracy"] = trials["Val_Accuracy"].map("{:.2%}".format)
    trials["Val_Loss"] = trials["Val_Loss"].round(4)
    show("All 20 trials, best first (selected by lowest validation loss)", trials.rename_axis("Rank"))
    top = trials.iloc[0]
    print(f"\n    Best trial {top['Trial ID']}: learning rate {top['learning_rate']}, unfreeze {top['unfreeze']}, "
          f"dropout {top['dropout']}, {top['optimizer']}, batch size {top['batch_size']}")
    show_report("resnet")

    # ============================================================
    # Step 6: Comparison
    # ============================================================
    section("Step 6: Best Model of Each Approach")
    table = pd.DataFrame(metrics).T.rename(index=MODEL_NAMES)
    show("Train / validation / test metrics", table.apply(
        lambda col: col.map("{:.4f}".format) if "F1" in col.name else col.map("{:.2%}".format)))
    table.to_csv(os.path.join(RESULTS_DIR, "comparison_metrics.csv"))
    grouped_bars(table[list(METRIC_COLORS)].rename(index=lambda s: s.replace(": ", ":\n")), METRIC_COLORS,
                 "Best model of each approach: train, validation and test", "Score", "comparison_metrics.png", percent=True)

    plot_confusion_side_by_side(test_labels, {key: predicted[key]["test"] for key in predicted})
    samples = np.linspace(0, len(test_labels) - 1, 8).astype(int)                      # 2 test images per class
    plot_predictions_side_by_side(test_224, test_labels, {key: predicted[key]["test"] for key in predicted}, samples)

    cnn_best_trial = cnn_trials.sort_values("Val_Loss").iloc[0]["Trial ID"]
    histories = {"cnn": (hyperband_history(os.path.join(CNN_DIR, "hyperband_narrowed"), cnn_best_trial),
                         f"best Hyperband trial {cnn_best_trial}")}
    if "unsupervised" in predicted:
        histories["unsupervised"] = (autoencoder_history(), "conv autoencoder (reconstruction)")
    resnet_trial_dir = os.path.join(RESNET_DIR, "random_search_resnet50_224", f"trial_{top['Trial ID']}")
    histories["resnet"] = (pd.read_csv(os.path.join(resnet_trial_dir, "history.csv")),
                           f"fine-tuning stage, best trial {top['Trial ID']}")
    plot_training_curves(histories)

    print(f"\nPlots saved to {RESULTS_DIR}")
    print(f"Demo finished in {(time.time() - start) / 60:.1f} min")
