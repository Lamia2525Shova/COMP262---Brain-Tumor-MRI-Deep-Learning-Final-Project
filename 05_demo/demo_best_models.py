# -*- coding: utf-8 -*-
"""
@author: Haripriya Gounalan
Live demo of our four best models - loads the saved models, no training:
  Step 1 - Load the dataset: images per class (Training / Testing folders)
  Step 2 - Preprocessing: steps, removed duplicates, class distribution after the 80/20 split, before / after images
  Step 3 - Best supervised model: SVM on HOG + LBP + intensity features (grid search on the validation split)
  Step 4 - Best unsupervised model: VAE -> PCA + L2 -> Gaussian Mixture (no labels, no pretrained weights)
  Step 5 - ResNet50 224x224 fine-tuned (Keras Tuner random search)
  Step 6 - ResNet50 224 features -> conv autoencoder (32-dim) -> Gaussian Mixture
  Step 7 - Comparison: train / validation / test metrics, confusion matrices, predictions and training curves side by side
Run (from the project folder):  python -u "05_demo/demo_best_models.py"
"""

import glob
import json
import os
import textwrap
import sys
import time

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
from demo_utils import (SVM_DIR, MODEL_COLORS, MODEL_KEYS, MODEL_NAMES, PROJECT_ROOT, RESNET_DIR, RESULTS_DIR, UNSUP_DIR,
                        VAE_FILE, crop_rectangle, load_dataset, load_models, predict)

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

svm_search_space = pd.DataFrame({"Values tried": [
    "raw pixels (64 x 64), HOG, LBP, HOG + LBP + intensity histograms", "none, standard, min-max",
    "none or 95% of the variance", "with or without flipped training copies", "RBF, polynomial (degree 3)",
    "0.1, 1, 10, 100", "0.3, 1, 3 x 'scale'"]},
    index=["Features", "Scaling", "PCA", "Flip augmentation", "Kernel", "C", "Gamma"])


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
    if percent:      # above the bars, so it never covers them
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(table.columns))
        ax.set_title(title, pad=28)
    else:
        ax.legend(frameon=False, loc="upper left")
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
    rows = (len(predictions) + 1) // 2                                   # 2 matrices per row: room for labels
    fig, axes = plt.subplots(rows, 2, figsize=(13, 6 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (key, predicted) in zip(axes, predictions.items()):
        matrix = confusion_matrix(labels, predicted, labels=range(len(classes)))
        percent = matrix / matrix.sum(1, keepdims=True)
        annot = np.array([[f"{c}\n{p:.1%}" for c, p in zip(row_c, row_p)] for row_c, row_p in zip(matrix, percent)])
        sns.heatmap(percent, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False, ax=ax,
                    xticklabels=classes, yticklabels=classes, annot_kws={"fontsize": 10})
        ax.set(xlabel="Predicted label", ylabel="True label")
        ax.set_title(f"{textwrap.fill(MODEL_NAMES[key], 40)}\ntest accuracy {(predicted == labels).mean():.2%}",
                     fontsize=12, fontweight="bold", color=MODEL_COLORS[key])
        plt.setp(ax.get_yticklabels(), rotation=0)
    for ax in axes[len(predictions):]:
        ax.axis("off")
    fig.suptitle("Test Confusion Matrices (rows: true class, % of each true class)", fontsize=15, fontweight="bold")
    plt.tight_layout()
    show_and_save(os.path.join(RESULTS_DIR, "confusion_matrices_side_by_side.png"))


def plot_predictions_side_by_side(images, labels, predictions, samples):
    """The same test images with the prediction of every model (green = correct, red = wrong)."""
    fig, axes = plt.subplots(1, len(samples), figsize=(2.6 * len(samples), 3.4 + 0.45 * len(predictions)))
    for ax, i in zip(axes, samples):
        ax.imshow(images[i])
        ax.set_title(f"True: {classes[labels[i]]}", fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for k, (key, predicted) in enumerate(predictions.items()):
            short = {"svm": "SVM", "vae": "VAE", "resnet": "ResNet50", "resnet_unsup": "ResNet+GMM"}[key]
            ax.text(0.5, -0.08 - 0.13 * k, f"{short}: {classes[predicted[i]]}", transform=ax.transAxes, ha="center",
                    va="top", fontsize=9, color="#1E8449" if predicted[i] == labels[i] else "#C0392B", fontweight="bold")
    fig.suptitle(f"Predictions of the {len(predictions)} Models on the Same Test Images (green = correct, red = wrong)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.08 + 0.075 * len(predictions))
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
    """Autoencoder reconstruction loss per epoch (saved by resnet224_autoencoder_gmm.py)."""
    csv = os.path.join(UNSUP_DIR, "autoencoder_history.csv")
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
        bottom.set(xlabel="Epoch", ylabel="MSE loss" if key == "resnet_unsup" else "Cross-entropy loss")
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
    print("    5. Different sizes   : cv2.resize()         -> 128 x 128 (SVM, VAE) or 224 x 224 (ResNet50)")
    print("    6. Pixel scaling     : grayscale features (SVM), / 255 (VAE) or preprocess_input() (ResNet50)")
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
    models_id = "svm|vae|resnet224|resnet224_autoencoder_gmm"   # which models the saved scores belong to
    if ("resnet_train_all" in saved and len(saved["resnet_train_all"]) == len(train_labels)
            and str(saved.get("models_id", "")) == models_id and "--recompute" not in sys.argv):
        # predictions of an earlier run of this script (same saved models): the demo then takes about a minute
        print("    Using the saved predictions of the best models (05_demo/results/model_scores.npz)")
        print('    To predict all images again:  python -u "05_demo/demo_best_models.py" --recompute')
        models = None
        keys = [k for k in MODEL_KEYS if f"{k}_test" in saved]
        def from_saved(key, split):
            scores, kind = saved[f"{key}_{split}"], str(saved[f"{key}_kind"])
            return (scores.argmin(1) if kind == "distance" else scores.argmax(1), scores, kind)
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
                 **{f"{key}_kind": test_pred[key][2] for key in test_pred}, models_id=models_id)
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
    # Step 3: Best Supervised Model - SVM
    # ============================================================
    section("Step 3: Best Supervised Model - SVM on hand-crafted features (128 x 128)")
    print("    Each image -> grayscale -> HOG (edges) + LBP (texture) + intensity histograms (2,180 features)")
    print("    -> SVM, chosen step by step on the validation split; trained on the training images + flipped copies")
    show("Search space", svm_search_space)
    show("Feature sets compared (validation)", pd.read_csv(os.path.join(SVM_DIR, "feature_comparison.csv"))
         .set_index("Feature Set")[["Extracted Features", "Val_Accuracy", "Val_Macro_F1"]].round(4))
    best = json.load(open(os.path.join(SVM_DIR, "best_hyperparameters.json")))
    show("Best SVM settings (highest validation macro F1)", pd.DataFrame({"Value": [
        best["method"], best["scaler"], best["pca"], best["flip"], best["svm"]["kernel"], best["svm"]["C"],
        f"{best['svm']['gamma']:.4f}"]}, index=["Features", "Scaling", "PCA", "Flip augmentation", "Kernel", "C", "Gamma"]))
    print("    The saved SVM has no probabilities: per-class scores in the demo = one-vs-one duels won (of 3);")
    print("    the class with most wins is the prediction (same as the SVM's own predict)")
    show_report("svm")

    def show_clustering(key):
        print(f"    Adjusted Rand Index (test): {adjusted_rand_score(test_labels, predicted[key]['test']):.4f}")
        tumor = test_labels != classes.index("notumor")
        print(f"    Tumor vs no tumor (test): {((predicted[key]['test'] != classes.index('notumor')) == tumor).mean():.2%} correct")
        show_report(key)

    # ============================================================
    # Step 4: Best Unsupervised Model - VAE + PCA + Gaussian Mixture
    # ============================================================
    section("Step 4: Best Unsupervised Model - VAE + PCA + Gaussian Mixture (128 x 128)")
    if "vae" in predicted:
        print("    Variational autoencoder trained from scratch on the images (64-dim latent, beta 1.0): no labels, no")
        print("    pretrained weights -> latent mean of each image -> PCA keeping 95% of the variance (27 dims) + L2")
        print("    normalization -> Gaussian Mixture with 4 clusters (full covariance)")
        print("    Labels are used only to name the clusters (Hungarian matching) and to evaluate.")
        print("    Note: the PCA and Gaussian Mixture in vae_model.pkl were fitted on the test images (vae_clustering.py)")
        show_clustering("vae")
    else:
        print(f"    Saved VAE bundle not found: {os.path.relpath(VAE_FILE, PROJECT_ROOT)}")

    # ============================================================
    # Step 5: Best State-of-the-Art Model - ResNet50 224 Fine-Tuned
    # ============================================================
    section("Step 5: ResNet50 224 x 224, fine-tuned (Keras Tuner random search)")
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
    # Step 6: ResNet50 Features + Autoencoder + Gaussian Mixture
    # ============================================================
    section("Step 6: ResNet50 224 features + conv autoencoder + Gaussian Mixture")
    if "resnet_unsup" in predicted:
        print("    Backbone of the ResNet50 above, frozen -> 7x7x2048 feature maps -> conv autoencoder trained only to")
        print("    reconstruct them (32-dim code) -> Gaussian Mixture with 4 clusters (fitted on the training codes)")
        print("    The backbone was fine-tuned with labels; the autoencoder and the clustering use none.")
        print("    Labels are used only to name the clusters (Hungarian matching on the training split) and to evaluate.")
        show_clustering("resnet_unsup")
    else:
        print(f"    Saved files not found in {os.path.relpath(UNSUP_DIR, PROJECT_ROOT)}")
        print('    Run once:  python -u "03_unsupervised_learning/resnet224_autoencoder_gmm.py"')

    # ============================================================
    # Step 7: Comparison
    # ============================================================
    section("Step 7: Our Four Best Models")
    table = pd.DataFrame(metrics).T.rename(index=MODEL_NAMES)
    show("Train / validation / test metrics", table.apply(
        lambda col: col.map("{:.4f}".format) if "F1" in col.name else col.map("{:.2%}".format)))
    table.to_csv(os.path.join(RESULTS_DIR, "comparison_metrics.csv"))
    grouped_bars(table[list(METRIC_COLORS)].rename(index=lambda s: s.replace(": ", ":\n")), METRIC_COLORS,
                 "Our four best models: train, validation and test", "Score", "comparison_metrics.png", percent=True)

    plot_confusion_side_by_side(test_labels, {key: predicted[key]["test"] for key in predicted})
    samples = np.linspace(0, len(test_labels) - 1, 8).astype(int)                      # 2 test images per class
    plot_predictions_side_by_side(test_224, test_labels, {key: predicted[key]["test"] for key in predicted}, samples)

    histories = {}                     # SVM and the pickled VAE have no epoch history: only the two ResNet50 models
    resnet_trial_dir = os.path.join(RESNET_DIR, "random_search_resnet50_224", f"trial_{top['Trial ID']}")
    histories["resnet"] = (pd.read_csv(os.path.join(resnet_trial_dir, "history.csv")),
                           f"fine-tuning stage, best trial {top['Trial ID']}")
    if "resnet_unsup" in predicted:
        histories["resnet_unsup"] = (autoencoder_history(), "conv autoencoder on ResNet50 features (reconstruction)")
    plot_training_curves(histories)

    print(f"\nPlots saved to {RESULTS_DIR}")
    print(f"Demo finished in {(time.time() - start) / 60:.1f} min")
