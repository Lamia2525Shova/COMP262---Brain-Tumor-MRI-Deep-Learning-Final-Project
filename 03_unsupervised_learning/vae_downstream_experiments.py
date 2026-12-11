# -*- coding: utf-8 -*-
"""
Created on Wed Nov 18 2026

@author: Daniel Augusto Ramirez Duenas

Downstream Connection Experiments: Variational Autoencoder (VAE) for Supervised Tasks.
Performs the two downstream connections required by the COMP 263 / 262 Term Project:
  1. Feature Extraction / Transfer Learning:
     Reuses the pre-trained VAE encoder as a feature extractor with a classification head.
  2. Generative Data Augmentation:
     Uses the VAE decoder to synthesize new realistic MRI training samples per tumor class,
     and trains the baseline CNN on the augmented dataset.
  3. Comparative Analysis:
     Directly compares Baseline CNN vs VAE Transfer Learning vs VAE Generative Augmentation.
"""

import os
import sys

os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Project setup: find project root and import shared modules
_here = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = _here if os.path.exists(os.path.join(_here, "model_utils.py")) else os.path.dirname(_here)
sys.path[:0] = [
    os.path.join(PROJECT_ROOT, d)
    for d in ("01_data_exploration_preprocessing", "03_unsupervised_learning", "utils")
]
os.chdir(PROJECT_ROOT)

import keras
from keras import layers
from keras.layers import Conv2D, Dense, Dropout, Flatten, Input, MaxPooling2D
from keras.models import Sequential
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from data_exploration import SEED, classes, section, show, testing_folder_path, training_folder_path
from model_utils import ModelTrainer, data_augmentation, free_gpu_memory, show_and_save
from preprocessing import image_size, normalize_and_encode, preprocess_dataset
from vae import VAE, Sampling, build_decoder, build_encoder, latent_dim

# Register custom Sampling layer so Keras can deserialize models containing it
keras.saving.get_custom_objects()["Sampling"] = Sampling

# ============================================================
# Configuration
# ============================================================
batch_size = 32
no_epochs = 30
patience = 5
synthetic_samples_per_class = 250  # 250 synthetic samples * 4 classes = 1,000 augmented images

results_dir = os.path.join(_here, "results", "vae_downstream")
os.makedirs(results_dir, exist_ok=True)

vae_weights_path = os.path.join(_here, "results", "vae", "vae_weights.weights.h5")

keras.utils.set_random_seed(SEED)
np.random.seed(SEED)


# ============================================================
# Helper: Build Baseline Simple CNN
# ============================================================
def build_simple_cnn(input_shape=(128, 128, 3), num_classes=4, name="Simple_CNN"):
    """Matches the exact baseline CNN architecture from 02_supervised learning/simple_cnn.py."""
    model = Sequential(name=name)
    model.add(Input(shape=input_shape))
    model.add(data_augmentation())
    model.add(Conv2D(32, kernel_size=(3, 3), activation="relu"))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Conv2D(128, kernel_size=(3, 3), activation="relu"))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Flatten())
    model.add(Dropout(0.5))
    model.add(Dense(128, activation="relu"))
    model.add(Dense(num_classes, activation="softmax"))
    return model


# ============================================================
# Helper: Build VAE Pretrained Transfer Learning Classifier
# ============================================================
def build_vae_transfer_classifier(pretrained_encoder, input_shape=(128, 128, 3), num_classes=4, freeze_encoder=False):
    """Builds a classifier on top of the pre-trained VAE latent representations."""
    # Direct feature extractor from inputs to z_mean (no sampling required for deterministic classification)
    feature_extractor = keras.Model(
        inputs=pretrained_encoder.input,
        outputs=pretrained_encoder.get_layer("z_mean").output,
        name="vae_feature_extractor"
    )

    if freeze_encoder:
        feature_extractor.trainable = False

    inputs = Input(shape=input_shape, name="mri_input")
    aug = data_augmentation()(inputs)
    features = feature_extractor(aug)

    x = layers.BatchNormalization()(features)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.4)(x)
    x = Dense(64, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation="softmax", name="class_output")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="VAE_Transfer_Classifier")


# ============================================================
# Helper: Generative Class-Conditional Sampling using VAE
# ============================================================
def generate_class_conditioned_samples(encoder, decoder, x_train, y_train_labels, num_classes=4, samples_per_class=250):
    """Generates synthetic MRI scans for each tumor class using latent class distributions."""
    print(f"\nExtracting latent representations for generative augmentation...")
    z_means, _, _ = encoder.predict(x_train, batch_size=batch_size, verbose=0)

    synthetic_images = []
    synthetic_labels = []

    for c in range(num_classes):
        class_indices = np.where(y_train_labels == c)[0]
        z_class = z_means[class_indices]

        # Class latent distribution: mean and standard deviation in z-space
        mu_c = np.mean(z_class, axis=0)
        sigma_c = np.std(z_class, axis=0)

        # Synthesize latent points around the class cluster
        # Using convex combinations of real class latent vectors + Gaussian perturbation
        sampled_z = []
        for _ in range(samples_per_class):
            idx_a, idx_b = np.random.choice(len(z_class), size=2, replace=False)
            alpha = np.random.uniform(0.2, 0.8)
            interp = alpha * z_class[idx_a] + (1.0 - alpha) * z_class[idx_b]
            noise = np.random.normal(0.0, 0.25 * sigma_c)
            sampled_z.append(interp + noise)

        sampled_z = np.array(sampled_z, dtype="float32")
        gen_imgs = decoder.predict(sampled_z, batch_size=batch_size, verbose=0)

        synthetic_images.append(gen_imgs)
        synthetic_labels.extend([c] * samples_per_class)
        print(f"  * Generated {samples_per_class} synthetic samples for class: '{classes[c]}'")

    synthetic_images = np.concatenate(synthetic_images, axis=0)
    synthetic_labels = np.array(synthetic_labels, dtype=np.int64)

    return synthetic_images, synthetic_labels


# ============================================================
# Helper: Plot Comparison of Experiments
# ============================================================
def plot_experiment_comparisons(results_df, save_path=None):
    """Generates a comparison bar chart of Accuracy, Macro F1, and Loss across methods."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    models = results_df["Model"].tolist()
    accuracies = (results_df["Test Accuracy"] * 100).tolist()
    macro_f1s = (results_df["Macro F1"] * 100).tolist()

    colors = ["#457B9D", "#2A9D8F", "#E76F51"]

    # 1. Accuracy Comparison
    bars1 = axes[0].bar(models, accuracies, color=colors, width=0.55)
    axes[0].set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
    axes[0].set_title("Test Accuracy Comparison", fontsize=13, fontweight="bold")
    axes[0].set_ylim(0, 105)
    axes[0].grid(axis="y", alpha=0.3)
    for bar in bars1:
        yval = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, yval + 1.5, f"{yval:.2f}%", ha="center", fontsize=10, fontweight="bold")

    # 2. Macro F1 Comparison
    bars2 = axes[1].bar(models, macro_f1s, color=colors, width=0.55)
    axes[1].set_ylabel("Macro F1-Score (%)", fontsize=11, fontweight="bold")
    axes[1].set_title("Macro F1-Score Comparison", fontsize=13, fontweight="bold")
    axes[1].set_ylim(0, 105)
    axes[1].grid(axis="y", alpha=0.3)
    for bar in bars2:
        yval = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, yval + 1.5, f"{yval:.2f}%", ha="center", fontsize=10, fontweight="bold")

    for ax in axes:
        ax.set_xticklabels(models, rotation=12, ha="right", fontsize=10)

    fig.suptitle("Unsupervised VAE Downstream Impact on Supervised Learning", fontsize=15, fontweight="bold")
    plt.tight_layout()
    show_and_save(save_path)


def plot_synthetic_grid(synthetic_images, synthetic_labels, class_names, samples_per_class=4, save_path=None):
    """Displays a grid of synthetic images generated by VAE per class."""
    fig, axes = plt.subplots(len(class_names), samples_per_class, figsize=(samples_per_class * 2.5, len(class_names) * 2.5))

    for c, c_name in enumerate(class_names):
        c_idxs = np.where(synthetic_labels == c)[0][:samples_per_class]
        for j, idx in enumerate(c_idxs):
            axes[c, j].imshow(synthetic_images[idx])
            axes[c, j].axis("off")
            if j == 0:
                axes[c, j].set_ylabel(c_name.capitalize(), fontsize=11, fontweight="bold")
            if c == 0:
                axes[c, j].set_title(f"Synthetic #{j+1}", fontsize=10)

    fig.suptitle("VAE-Synthesized Brain MRIs for Generative Data Augmentation", fontsize=13, fontweight="bold")
    plt.tight_layout()
    show_and_save(save_path)


# ============================================================
# Main Execution Pipeline
# ============================================================
if __name__ == "__main__":
    section("Downstream Experiments: VAE Transfer Learning vs Generative Augmentation")

    if not os.path.exists(training_folder_path) or not os.path.exists(testing_folder_path):
        sys.exit(f"[ERROR] Dataset folders not found. Please check '{training_folder_path}' and '{testing_folder_path}'.")

    if not os.path.exists(vae_weights_path):
        sys.exit(f"[ERROR] VAE weights not found at '{vae_weights_path}'. Please run vae.py first.")

    # ------------------------------------------------------------
    # Step 1: Load and Preprocess Original Dataset
    # ------------------------------------------------------------
    section("Step 1: Load and Prepare MRI Data")

    train_images, train_labels_raw = preprocess_dataset(training_folder_path)
    test_images,  test_labels_raw  = preprocess_dataset(testing_folder_path)

    x_train_full, y_train_full = normalize_and_encode(train_images, train_labels_raw)
    x_test,       y_test       = normalize_and_encode(test_images,  test_labels_raw)

    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full, y_train_full, test_size=0.20, stratify=train_labels_raw, random_state=SEED
    )
    train_labels_split = np.argmax(y_train, axis=1)

    # ------------------------------------------------------------
    # Step 2: Load Trained VAE (Encoder and Decoder)
    # ------------------------------------------------------------
    section("Step 2: Load Pretrained Variational Autoencoder")

    input_shape = (*image_size, 3)
    num_classes = len(classes)

    encoder = build_encoder(input_shape=input_shape, latent_dim=latent_dim)
    decoder = build_decoder(latent_dim=latent_dim)
    vae = VAE(encoder, decoder, beta=1.0)

    # Build and load weights
    _ = vae(x_train[:2])
    vae.load_weights(vae_weights_path)
    print(f"Successfully loaded trained VAE weights from: {vae_weights_path}")

    experiment_records = []

    # ------------------------------------------------------------
    # Experiment 1: Baseline Simple CNN (Trained from Scratch)
    # ------------------------------------------------------------
    section("Experiment 1: Baseline Simple CNN (From Scratch)")
    free_gpu_memory()

    base_cnn = build_simple_cnn(input_shape=input_shape, num_classes=num_classes, name="Baseline_Simple_CNN")
    base_trainer = ModelTrainer(
        base_cnn, "Baseline Simple CNN",
        x_train, y_train, x_val, y_val, x_test, y_test,
        class_names=classes, class_weight="balanced",
        batch_size=batch_size, no_epochs=no_epochs, patience=patience,
        results_dir=os.path.join(results_dir, "baseline_cnn"),
        verbosity=2
    )
    base_history = base_trainer.train()
    base_score, base_preds = base_trainer.evaluate()

    base_rep = classification_report(np.argmax(y_test, axis=1), np.argmax(base_preds, axis=1), output_dict=True)
    experiment_records.append({
        "Model": "Baseline CNN (Scratch)",
        "Strategy": "Standard Supervised Training",
        "Test Accuracy": round(base_score.get("accuracy", 0.0), 4),
        "Test Loss": round(base_score.get("loss", 0.0), 4),
        "Macro Precision": round(base_rep["macro avg"]["precision"], 4),
        "Macro Recall": round(base_rep["macro avg"]["recall"], 4),
        "Macro F1": round(base_rep["macro avg"]["f1-score"], 4),
    })

    # ------------------------------------------------------------
    # Experiment 2: Self-Supervised Transfer Learning (VAE Encoder)
    # ------------------------------------------------------------
    section("Experiment 2: VAE Pretrained Encoder (Feature Extraction)")
    free_gpu_memory()

    transfer_model = build_vae_transfer_classifier(
        pretrained_encoder=encoder,
        input_shape=input_shape,
        num_classes=num_classes,
        freeze_encoder=False
    )
    transfer_trainer = ModelTrainer(
        transfer_model, "VAE Pretrained Classifier",
        x_train, y_train, x_val, y_val, x_test, y_test,
        class_names=classes, class_weight="balanced",
        optimizer=keras.optimizers.Adam(learning_rate=3e-4),
        batch_size=batch_size, no_epochs=no_epochs, patience=patience,
        results_dir=os.path.join(results_dir, "vae_transfer"),
        verbosity=2
    )
    transfer_history = transfer_trainer.train()
    transfer_score, transfer_preds = transfer_trainer.evaluate()

    transfer_rep = classification_report(np.argmax(y_test, axis=1), np.argmax(transfer_preds, axis=1), output_dict=True)
    experiment_records.append({
        "Model": "VAE Feature Extractor",
        "Strategy": "Pretrained VAE Encoder Transfer",
        "Test Accuracy": round(transfer_score.get("accuracy", 0.0), 4),
        "Test Loss": round(transfer_score.get("loss", 0.0), 4),
        "Macro Precision": round(transfer_rep["macro avg"]["precision"], 4),
        "Macro Recall": round(transfer_rep["macro avg"]["recall"], 4),
        "Macro F1": round(transfer_rep["macro avg"]["f1-score"], 4),
    })

    # ------------------------------------------------------------
    # Experiment 3: Generative Data Augmentation (VAE Synthesized)
    # ------------------------------------------------------------
    section("Experiment 3: Generative Data Augmentation using VAE Decoder")
    free_gpu_memory()

    # Generate synthetic samples per class
    synth_x, synth_y = generate_class_conditioned_samples(
        encoder=encoder,
        decoder=decoder,
        x_train=x_train,
        y_train_labels=train_labels_split,
        num_classes=num_classes,
        samples_per_class=synthetic_samples_per_class
    )

    # Save visual verification grid of synthetic images
    plot_synthetic_grid(
        synth_x, synth_y, classes, samples_per_class=4,
        save_path=os.path.join(results_dir, "vae_synthetic_augmentation_samples.png")
    )

    # Combine original training set with synthetic data
    synth_y_onehot = keras.utils.to_categorical(synth_y, num_classes=num_classes)
    x_train_augmented = np.concatenate([x_train, synth_x], axis=0)
    y_train_augmented = np.concatenate([y_train, synth_y_onehot], axis=0)

    # Shuffle the augmented dataset
    shuffle_idx = np.random.permutation(len(x_train_augmented))
    x_train_augmented = x_train_augmented[shuffle_idx]
    y_train_augmented = y_train_augmented[shuffle_idx]

    print(f"\nTraining set size before augmentation: {len(x_train)}")
    print(f"Training set size after VAE augmentation: {len(x_train_augmented)} (+{len(synth_x)} synthetic images)")

    gen_cnn = build_simple_cnn(input_shape=input_shape, num_classes=num_classes, name="VAE_Augmented_CNN")
    gen_trainer = ModelTrainer(
        gen_cnn, "VAE Augmented CNN",
        x_train_augmented, y_train_augmented, x_val, y_val, x_test, y_test,
        class_names=classes, class_weight="balanced",
        batch_size=batch_size, no_epochs=no_epochs, patience=patience,
        results_dir=os.path.join(results_dir, "vae_augmented_cnn"),
        verbosity=2
    )
    gen_history = gen_trainer.train()
    gen_score, gen_preds = gen_trainer.evaluate()

    gen_rep = classification_report(np.argmax(y_test, axis=1), np.argmax(gen_preds, axis=1), output_dict=True)
    experiment_records.append({
        "Model": "VAE Generative Augmentation",
        "Strategy": "CNN + VAE Synthetic Samples",
        "Test Accuracy": round(gen_score.get("accuracy", 0.0), 4),
        "Test Loss": round(gen_score.get("loss", 0.0), 4),
        "Macro Precision": round(gen_rep["macro avg"]["precision"], 4),
        "Macro Recall": round(gen_rep["macro avg"]["recall"], 4),
        "Macro F1": round(gen_rep["macro avg"]["f1-score"], 4),
    })

    # ------------------------------------------------------------
    # Step 4: Summary and Comparison
    # ------------------------------------------------------------
    section("Step 4: Consolidated Comparison and Analysis")

    summary_df = pd.DataFrame(experiment_records)
    csv_path = os.path.join(results_dir, "vae_supervised_comparison.csv")
    summary_df.to_csv(csv_path, index=False)

    print("\n--- Summary Table of Downstream Experiments ---")
    print(summary_df.to_string(index=False))
    print(f"\nSummary table saved to: {csv_path}")

    # Plot comparison bar charts
    plot_experiment_comparisons(summary_df, save_path=os.path.join(results_dir, "vae_supervised_comparison_chart.png"))

    print("\n" + "=" * 70)
    print(" Downstream Experiments Complete! Results saved to:", results_dir)
    print("=" * 70)
