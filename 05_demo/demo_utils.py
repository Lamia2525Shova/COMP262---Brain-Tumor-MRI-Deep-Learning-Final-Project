# -*- coding: utf-8 -*-
"""
@author: Haripriya Gounalan
Shared code for the demos (demo_best_models.py and app.py): loads our best model of each approach and predicts with it.
  - Supervised       : tuned CNN (02_supervised learning/results/cnn_tuning)                       128 x 128, pixels / 255
  - Unsupervised     : tuned ResNet50 128 features (experiment 4) -> conv autoencoder (32-dim code) -> Gaussian Mixture
                       (03_unsupervised_learning/results/unsupervised_clustering)                 128 x 128
  - State of the art : ResNet50 fine-tuned with the best Keras Tuner settings
                       (04_pretrained_model_finetuning/results/pretrained_resnet50_tuning_224)    224 x 224
Images are preprocessed exactly like in training (preprocessing.py): duplicates removed (datasets only), BGR -> RGB,
black margins cropped, resized with INTER_AREA.
"""

import hashlib
import os
import sys
os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")

# Project setup (same as the other scripts): the shared folders are importable and paths are relative to the project folder
_here = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = _here if os.path.exists(os.path.join(_here, "model_utils.py")) else os.path.dirname(_here)
sys.path[:0] = [os.path.join(PROJECT_ROOT, d) for d in ("01_data_exploration_preprocessing", "utils")]
os.chdir(PROJECT_ROOT)

import cv2
import keras
import torch
import numpy as np
import pandas as pd
from keras.applications.resnet50 import preprocess_input
from scipy.stats import multivariate_normal

from data_exploration import classes
from preprocessing import crop_box, crop_img

# ============================================================
# Saved models and results
# ============================================================
CNN_DIR    = os.path.join(PROJECT_ROOT, "02_supervised learning", "results", "cnn_tuning")
RESNET_DIR = os.path.join(PROJECT_ROOT, "04_pretrained_model_finetuning", "results", "pretrained_resnet50_tuning_224")
UNSUP_DIR  = os.path.join(PROJECT_ROOT, "03_unsupervised_learning", "results", "unsupervised_clustering")
UNSUP_SOURCE = "sota"   # best experiment of unsupervised_clustering.py: features of our tuned ResNet50 128
UNSUP_BACKBONE = os.path.join(PROJECT_ROOT, "04_pretrained_model_finetuning", "results", "pretrained_resnet50_128_tuning",
                              "resnet50_tuned_best.keras")
RESULTS_DIR = os.path.join(_here, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MODEL_NAMES = {"cnn": "Supervised: tuned CNN",
               "unsupervised": "Unsupervised: autoencoder + clustering",
               "resnet": "State of the art: ResNet50 fine-tuned"}
MODEL_COLORS = {"cnn": "#3C6E8F", "unsupervised": "#B5651D", "resnet": "#0B7472"}


# ============================================================
# Preprocessing (same steps as preprocessing.py, both image sizes from one crop)
# ============================================================
def preprocess_image(img_bgr):
    """One image (as read by cv2): RGB, cropped to the brain, resized to 128 (CNN) and 224 (ResNet50)."""
    img = crop_img(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    return (cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA),
            cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA))


def load_dataset(dataset_path):
    """Read every image once (same order and duplicate rule as preprocess_dataset):
    returns images at 128 and 224, labels, and a table of the duplicate files that were removed."""
    images_128, images_224, labels, seen, removed = [], [], [], {}, []
    for label, folder in enumerate(classes):
        for filename in sorted(os.listdir(os.path.join(dataset_path, folder))):
            path = os.path.join(dataset_path, folder, filename)
            with open(path, "rb") as file:
                md5 = hashlib.md5(file.read()).hexdigest()                          # same fingerprint = same image
            if md5 in seen:
                removed.append({"Class": folder, "Removed file": filename, "Copy of": seen[md5]})
                continue
            seen[md5] = f"{folder}/{filename}"
            img = cv2.imread(path)
            if img is None:
                continue
            small, large = preprocess_image(img)
            images_128.append(small)
            images_224.append(large)
            labels.append(label)
    return (np.asarray(images_128, dtype=np.uint8), np.asarray(images_224, dtype=np.uint8),
            np.asarray(labels, dtype=np.int64), pd.DataFrame(removed, columns=["Class", "Removed file", "Copy of"]))


def decode_upload(file_bytes):
    """Uploaded file -> image as cv2 reads it (3-channel BGR), or None if it is not an image."""
    return cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR)


# ============================================================
# Load the Three Best Models
# ============================================================
def unsupervised_available():
    return all(os.path.exists(os.path.join(UNSUP_DIR, f"{UNSUP_SOURCE}_{f}")) for f in ("encoder.keras", "clustering.npz"))


def load_models():
    """The saved best models (no training). The unsupervised model is skipped if its files are not there yet."""
    models = {"cnn": keras.models.load_model(os.path.join(CNN_DIR, "tuned_cnn_best.keras")),
              "resnet": keras.models.load_model(os.path.join(RESNET_DIR, "resnet50_tuned_best.keras"))}
    if unsupervised_available():
        models["unsupervised"] = {
            "base": keras.models.load_model(UNSUP_BACKBONE).get_layer("resnet50"),   # 4x4x2048 feature maps at 128
            "encoder": keras.models.load_model(os.path.join(UNSUP_DIR, f"{UNSUP_SOURCE}_encoder.keras")),
            "params": dict(np.load(os.path.join(UNSUP_DIR, f"{UNSUP_SOURCE}_clustering.npz")))}
    return models


# ============================================================
# Predict
# ============================================================
def cluster_scores(params, z):
    """Per class (cluster mapped to its class): GMM -> probability of each cluster;
    K-Means / Agglomerative -> distance to each cluster centre (smaller = closer)."""
    if "means" in params:
        # atleast_1d: for a single image logpdf returns a scalar, not an array
        log_lik = np.stack([np.log(w) + np.atleast_1d(multivariate_normal(m, c, allow_singular=True).logpdf(z))
                            for m, c, w in zip(params["means"], params["covariances"], params["weights"])], axis=1)
        prob = np.exp(log_lik - log_lik.max(1, keepdims=True))
        scores, kind = prob / prob.sum(1, keepdims=True), "probability"
    else:
        scores, kind = np.sqrt(((z[:, None, :] - params["centres"][None]) ** 2).sum(-1)), "distance"
    by_class = np.empty_like(scores)
    by_class[:, params["mapping"]] = scores                                          # column = class, not cluster
    return by_class, kind


def predict(models, images_128, images_224, batch_size=32, verbose=False):
    """Predictions of every loaded model for a batch of preprocessed images.
    CNN and the unsupervised model use the 128 x 128 images, the ResNet50 (state of the art) the 224 x 224 ones.
    Returns {model key: (predicted class, scores per class, "probability" or "distance")}."""
    def numpy(x):
        return keras.ops.convert_to_numpy(x)

    n, out = len(images_224), {}
    batches = range(0, n, batch_size)
    resnet = models["resnet"]
    backbone = resnet.get_layer("resnet50")
    head = resnet.layers[resnet.layers.index(backbone) + 1:]                   # pooling -> dropout -> dense
    u = models.get("unsupervised")
    cnn_probs, resnet_probs, codes = [], [], []
    with torch.no_grad():                                                         # inference only: no gradients kept
        for done, i in enumerate(batches, start=1):
            cnn_probs.append(numpy(models["cnn"](images_128[i:i + batch_size].astype("float32") / 255, training=False)))
            maps = backbone(preprocess_input(images_224[i:i + batch_size].astype("float32")), training=False)
            x = maps
            for layer in head:
                x = layer(x, training=False)
            resnet_probs.append(numpy(x))
            if u is not None:
                maps_128 = u["base"](preprocess_input(images_128[i:i + batch_size].astype("float32")), training=False)
                codes.append(numpy(u["encoder"](maps_128 / float(u["params"]["scale"]), training=False)))
            if verbose and (done % 20 == 0 or done == len(batches)):
                print(f"\r      {min(i + batch_size, n):,} / {n:,} images", end="", flush=True)
    if verbose:
        print()
    torch.cuda.empty_cache()
    cnn_probs, resnet_probs = np.concatenate(cnn_probs), np.concatenate(resnet_probs)
    out["cnn"] = (cnn_probs.argmax(1), cnn_probs, "probability")
    if u is not None:
        z = (np.concatenate(codes) - u["params"]["scaler_mean"]) / u["params"]["scaler_scale"]
        scores, kind = cluster_scores(u["params"], z)
        out["unsupervised"] = (scores.argmax(1) if kind == "probability" else scores.argmin(1), scores, kind)
    out["resnet"] = (resnet_probs.argmax(1), resnet_probs, "probability")
    return out


def crop_rectangle(img_bgr):
    """(x, y, w, h) of the region kept by the crop, for drawing on the original image."""
    return crop_box(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
