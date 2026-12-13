# -*- coding: utf-8 -*-
"""
@author: Haripriya Gounalan
Shared code for the demos (demo_best_models.py and app.py): loads our four best models and predicts with them.
  - Supervised           : SVM (RBF kernel) on HOG + LBP + intensity features, trained with flipped copies
                           (02_supervised learning/results/svm/svm_best.joblib)                   128 x 128, grayscale
  - Unsupervised         : VAE (64-dim latent) -> PCA 95% (27 dims) + L2 -> Gaussian Mixture, no labels, no pretrained
                           weights (03_unsupervised_learning/saved_models/vae_model.pkl)          128 x 128, pixels / 255
  - ResNet50 supervised  : ResNet50 fine-tuned with the best Keras Tuner settings
                           (04_pretrained_model_finetuning/results/pretrained_resnet50_tuning_224) 224 x 224
  - ResNet50 + unsupervised: frozen backbone of that ResNet50 -> conv autoencoder (32-dim code) -> Gaussian Mixture
                           (03_unsupervised_learning/results/resnet224_autoencoder_gmm)           224 x 224
Grad-CAM (gradcam): heatmap of where the fine-tuned ResNet50 looked, for the app's prediction page.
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

import pickle

import joblib

import cv2
import keras
import torch
import numpy as np
import pandas as pd
from keras.applications.resnet50 import preprocess_input
from scipy.stats import multivariate_normal
from sklearn.preprocessing import normalize

from data_exploration import classes
from preprocessing import crop_box, crop_img

# ============================================================
# Saved models and results
# ============================================================
SVM_DIR    = os.path.join(PROJECT_ROOT, "02_supervised learning", "results", "svm")
SVM_FILE   = os.path.join(SVM_DIR, "svm_best.joblib")
RESNET_DIR = os.path.join(PROJECT_ROOT, "04_pretrained_model_finetuning", "results", "pretrained_resnet50_tuning_224")
UNSUP_DIR  = os.path.join(PROJECT_ROOT, "03_unsupervised_learning", "results", "resnet224_autoencoder_gmm")
VAE_FILE   = os.path.join(PROJECT_ROOT, "03_unsupervised_learning", "saved_models", "vae_model.pkl")
RESULTS_DIR = os.path.join(_here, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MODEL_KEYS = ["svm", "vae", "resnet", "resnet_unsup"]           # order in every table and plot
MODEL_NAMES = {"svm": "Supervised: SVM",
               "vae": "Unsupervised: VAE + PCA + GMM",
               "resnet": "ResNet50: fine-tuned (supervised)",
               "resnet_unsup": "ResNet50 features: autoencoder + GMM"}
MODEL_COLORS = {"svm": "#3C6E8F", "vae": "#B5651D", "resnet": "#0B7472", "resnet_unsup": "#7B4F9D"}


# ============================================================
# Preprocessing (same steps as preprocessing.py, both image sizes from one crop)
# ============================================================
def preprocess_image(img_bgr):
    """One image (as read by cv2): RGB, cropped to the brain, resized to 128 (SVM, VAE) and 224 (ResNet50)."""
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
# Load the Four Best Models
# ============================================================
def resnet_unsup_available():
    return all(os.path.exists(os.path.join(UNSUP_DIR, f)) for f in ("encoder.keras", "clustering.npz"))


def available_keys():
    """Models whose saved files are present (the two unsupervised ones are skipped if missing)."""
    present = {"svm": os.path.exists(SVM_FILE), "vae": os.path.exists(VAE_FILE), "resnet": True, "resnet_unsup": resnet_unsup_available()}
    return [k for k in MODEL_KEYS if present[k]]


def load_vae():
    """Daniel's exported bundle: VAE encoder weights + fitted PCA and Gaussian Mixture + cluster -> class mapping.
    The pickle holds only numpy arrays and scikit-learn objects; the encoder is rebuilt from vae.py and gets the weights."""
    sys.path.insert(0, os.path.join(PROJECT_ROOT, "03_unsupervised_learning"))
    from vae import build_encoder
    with open(VAE_FILE, "rb") as file:
        bundle = pickle.load(file)
    encoder = build_encoder((*bundle["config"]["image_size"], 3), bundle["config"]["latent_dim"])
    encoder.set_weights(bundle["encoder_weights"])
    mapping = np.array([bundle["cluster_to_class"][c] for c in range(len(classes))])
    return {"encoder": encoder, "pca": bundle["pca"], "gmm": bundle["gmm"], "mapping": mapping}


def load_svm():
    """Vaishnavi's saved SVM pipeline + the feature extractor of svm.py (same features as in training)."""
    sys.path.insert(0, os.path.join(PROJECT_ROOT, "02_supervised learning"))
    from svm import FeatureExtractor
    bundle = joblib.load(SVM_FILE)
    return {"pipeline": bundle["pipeline"], "features": FeatureExtractor(bundle["method"])}


def svm_votes(pipeline, features):
    """SVM scores per class: the 4-class SVC is 6 one-vs-one SVMs; each class plays 3 of them.
    Score = duels won / 3. The class with most wins is the prediction (ties -> lower class index), exactly like
    pipeline.predict (the saved SVM has no probabilities)."""
    svc = pipeline[-1]
    svc.decision_function_shape = "ovo"                     # one column per pair (0,1), (0,2), ..., (2,3)
    duels = np.atleast_2d(pipeline.decision_function(features))
    svc.decision_function_shape = "ovr"
    wins = np.zeros((len(features), len(classes)))
    pairs = [(i, j) for i in range(len(classes)) for j in range(i + 1, len(classes))]
    for k, (i, j) in enumerate(pairs):
        wins[:, i] += duels[:, k] > 0
        wins[:, j] += duels[:, k] <= 0
    return wins.argmax(1), wins / (len(classes) - 1), "votes"


def load_models():
    """The saved best models (no training). A model is skipped if its files are not there."""
    models = {"resnet": keras.models.load_model(os.path.join(RESNET_DIR, "resnet50_tuned_best.keras"))}
    if os.path.exists(SVM_FILE):
        models["svm"] = load_svm()
    if os.path.exists(VAE_FILE):
        models["vae"] = load_vae()
    if resnet_unsup_available():    # same ResNet50 224 backbone as models["resnet"]: its feature maps are reused
        models["resnet_unsup"] = {"encoder": keras.models.load_model(os.path.join(UNSUP_DIR, "encoder.keras")),
                                  "params": dict(np.load(os.path.join(UNSUP_DIR, "clustering.npz")))}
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
    SVM and VAE use the 128 x 128 images, the two ResNet50 models the 224 x 224 ones (one backbone pass for both).
    Returns {model key: (predicted class, scores per class, kind)}; kind is "probability", "votes" (SVM: share of
    its one-vs-one duels each class won) or "distance"."""
    def numpy(x):
        return keras.ops.convert_to_numpy(x)

    n, out = len(images_224), {}
    batches = range(0, n, batch_size)
    resnet = models["resnet"]
    backbone = resnet.get_layer("resnet50")
    head = resnet.layers[resnet.layers.index(backbone) + 1:]                   # pooling -> dropout -> dense
    u, v = models.get("resnet_unsup"), models.get("vae")
    resnet_probs, codes, vae_codes = [], [], []
    with torch.no_grad():                                                         # inference only: no gradients kept
        for done, i in enumerate(batches, start=1):
            if v is not None:
                pixels = images_128[i:i + batch_size].astype("float32") / 255
                vae_codes.append(numpy(v["encoder"](pixels, training=False)[0]))      # z_mean (no sampling)
            maps = backbone(preprocess_input(images_224[i:i + batch_size].astype("float32")), training=False)
            x = maps
            for layer in head:
                x = layer(x, training=False)
            resnet_probs.append(numpy(x))
            if u is not None:
                codes.append(numpy(u["encoder"](maps / float(u["params"]["scale"]), training=False)))
            if verbose and (done % 20 == 0 or done == len(batches)):
                print(f"\r      {min(i + batch_size, n):,} / {n:,} images", end="", flush=True)
    if verbose:
        print()
    torch.cuda.empty_cache()
    resnet_probs = np.concatenate(resnet_probs)
    s = models.get("svm")
    if s is not None:
        out["svm"] = svm_votes(s["pipeline"], s["features"].extract(images_128))
    if v is not None:
        prob = v["gmm"].predict_proba(normalize(v["pca"].transform(np.concatenate(vae_codes))))
        scores = np.empty_like(prob)
        scores[:, v["mapping"]] = prob                                              # column = class, not cluster
        out["vae"] = (scores.argmax(1), scores, "probability")
    out["resnet"] = (resnet_probs.argmax(1), resnet_probs, "probability")
    if u is not None:
        z = (np.concatenate(codes) - u["params"]["scaler_mean"]) / u["params"]["scaler_scale"]
        scores, kind = cluster_scores(u["params"], z)
        out["resnet_unsup"] = (scores.argmax(1) if kind == "probability" else scores.argmin(1), scores, kind)
    return {k: out[k] for k in MODEL_KEYS if k in out}


# ============================================================
# Grad-CAM (ResNet50 only): where the model looked
# ============================================================
def gradcam(resnet, image_224):
    """Grad-CAM heatmap of the fine-tuned ResNet50 for its predicted class, for one preprocessed 224 x 224 image.
    The head is global average pooling -> dropout -> dense, so the Grad-CAM weights of the 7 x 7 x 2048 feature maps
    are exactly the dense weights of the class: heatmap = ReLU(feature maps . weights), scaled to 0-1.
    Returns (predicted class, its probability, heatmap 224 x 224 RGB, heatmap over the image)."""
    backbone = resnet.get_layer("resnet50")
    head = resnet.layers[resnet.layers.index(backbone) + 1:]                   # pooling -> dropout -> dense
    weights = keras.ops.convert_to_numpy([layer for layer in head if hasattr(layer, "kernel")][-1].kernel)
    with torch.no_grad():
        maps = backbone(preprocess_input(image_224[None].astype("float32")), training=False)
        x = maps
        for layer in head:
            x = layer(x, training=False)
    maps, probs = keras.ops.convert_to_numpy(maps)[0], keras.ops.convert_to_numpy(x)[0]
    predicted = int(probs.argmax())
    cam = np.maximum(maps @ weights[:, predicted], 0)                          # 7 x 7: importance of each region
    cam = cv2.resize(cam / (cam.max() + 1e-8), (224, 224), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    heatmap = cv2.cvtColor(cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay = (0.55 * image_224 + 0.45 * heatmap).astype(np.uint8)
    return predicted, float(probs[predicted]), heatmap, overlay


def crop_rectangle(img_bgr):
    """(x, y, w, h) of the region kept by the crop, for drawing on the original image."""
    return crop_box(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
