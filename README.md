# COMP263 – Brain Tumor MRI Classification (Group 5)

Classifying brain MRI images into 4 classes: glioma, meningioma, pituitary, no tumor.
We compare three approaches: supervised learning, unsupervised learning and state-of-the-art (SOTA) pretrained models.

## Group Members

| Member | Category | Model |
|---|---|---|
| Vaishnavi Aju | Supervised Learning | SVM |
| Lamia Alam Shova | Supervised Learning | CNN |
| Chitra Savaj | Unsupervised Learning | Autoencoder |
| Daniel Augusto Ramirez Duenas | Unsupervised Learning | Variational Autoencoder |
| Haripriya Gounalan | SOTA Models | ResNet50, data preprocessing |
| Abdallah Fardin Divkar | SOTA Models | EfficientNetB0, DenseNet121 |

## Dataset

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Kaggle, Masoud Nickparvar):
7,200 images, 5,600 for training and 1,600 for testing. It is not included in this repository.

**Download:** on the Kaggle page click **Download**, then unzip into a `data` folder in the project root:

```
data/Training/{glioma, meningioma, notumor, pituitary}
data/Testing/{glioma, meningioma, notumor, pituitary}
```

**Processing:** done automatically by every script (`01_data_exploration_preprocessing/preprocessing.py`):
1. Crop each image to the brain and resize it (128x128 or 224x224)
2. Remove duplicate images (171 training, 16 test)
3. Scale pixels (divide by 255, or ImageNet preprocessing for pretrained models)
4. Split training images 80/20 into training (4,343) and validation (1,086); test set: 1,584 images

## Libraries

Python 3.13 with: `torch`, `keras` (PyTorch backend), `keras-tuner`, `numpy`, `pandas`, `matplotlib`, `seaborn`,
`scikit-learn`, `opencv-python-headless`, `pillow`, `umap-learn` (unsupervised plots). Exact versions are in `requirements.txt`.

```powershell
pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128   # PyTorch with GPU support
pip install -r requirements.txt
```

A GPU is recommended. Pretrained models download their ImageNet weights on first run, so an internet connection is needed.

## How to Run

Run each script from the project root (the folder containing `data/`):

```powershell
python "01_data_exploration_preprocessing/data_exploration.py"
python "02_supervised learning/simple_cnn.py"
python "04_pretrained_model_finetuning/pretrained_resnet50_224.py"
python "03_unsupervised_learning/unsupervised_clustering.py"
python "03_unsupervised_learning/vae.py"
python "03_unsupervised_learning/vae_clustering.py"
```

| Folder | Scripts |
|---|---|
| `01_data_exploration_preprocessing/` | `data_exploration.py`, `preprocessing.py` |
| `02_supervised learning/` | `simple_cnn.py`, `cnn_tuning.py`, `svm.py` |
| `03_unsupervised_learning/` | `unsupervised_clustering.py`, `vae.py`, `vae_clustering.py` |
| `04_pretrained_model_finetuning/` | `model_screening.py`, `pretrained_resnet50_128.py`, `pretrained_resnet50_224.py`, `pretrained_resnet50_tuning_128.py`, `pretrained_resnet50_tuning_224.py`, EfficientNetB0 and DenseNet121 scripts |

Each script saves its results (logs, CSVs, plots) to a `results/` folder next to it.

**Save a log:** add `2>&1 | Tee-Object <log file>` (PowerShell) or `2>&1 | tee <log file>` (Linux/macOS).

**Long runs** (`cnn_tuning.py`, the ResNet50 224 and tuning scripts, several hours each) were run on a Kaggle GPU.
See [RUN_INSTRUCTIONS.md](RUN_INSTRUCTIONS.md) for the Kaggle steps.

## Results

The supervised and SOTA models were selected by their lowest validation loss (train and validation accuracy are from
that best epoch); the unsupervised model by its validation macro F1. Test results are on the 1,584 test images.

| Category | Best Model | Train Accuracy | Val Accuracy | Test Accuracy | Macro F1 |
|---|---|---|---|---|---|
| Supervised | Tuned CNN | 95.14% | 95.76% | 91.22% | 90.94% |
| Unsupervised | Tuned ResNet50 features + autoencoder + Gaussian Mixture (128x128) | 96.59% | 95.03% | 92.93% | 92.73% |
| SOTA | ResNet50, fine-tuned and tuned (224x224) | 99.75% | 98.99% | **95.96%** | 95.86% |

### Unsupervised experiments

`unsupervised_clustering.py` runs four experiments that differ only in the input of the convolutional autoencoder.
Everything else is identical: 128x128 images, a 32-dim autoencoder bottleneck trained on reconstruction only (MSE),
and a Gaussian Mixture with 4 clusters fitted without labels. Each cluster is named after one class with the
Hungarian method (training labels); labels are not used to train the autoencoder or the clustering.

| # | Autoencoder input | Labels in the features | Test Accuracy | Macro F1 |
|---|---|---|---|---|
| 1 | Raw images (no feature extraction) | none | 42.93% | 42.70% |
| 2 | ResNet50 with ImageNet weights, frozen (4x4x2048 feature maps) | none | 46.59% | 45.24% |
| 3 | Our baseline fine-tuned ResNet50 128 (`pretrained_resnet50_128.py`, Stage 2) | backbone only | 62.18% | 61.15% |
| 4 | Our tuned ResNet50 128 (`pretrained_resnet50_tuning_128.py`) | backbone only | **92.93%** | **92.73%** |

Better features give better clusters: experiments 1 and 2 are fully unsupervised, while in 3 and 4 the ResNet50
backbone was fine-tuned with labels before being used frozen as a feature extractor. Experiment 4 was picked by
validation macro F1 (0.9505). A 128-dim bottleneck was also tried and was much worse (66.48% for experiment 4).

### Variational autoencoder (VAE)

`vae.py` trains a convolutional VAE directly on the 128x128 images with a 64-dim latent space (beta = 1.0, no labels).
On the test set it reaches a reconstruction MSE of 0.0096 (PSNR 20.18 dB) and generates synthetic MRIs by sampling from
the latent prior. `vae_clustering.py` then runs K-Means and Gaussian Mixture clustering (4 clusters, aligned with the
Hungarian method) on the test embeddings after keeping 95% of the variance with PCA (27 dims) and L2-normalizing.

| Representation | Clustering | Silhouette | ARI | NMI | Test Accuracy |
|---|---|---|---|---|---|
| Raw VAE latent (64D) | K-Means | 0.0826 | 0.1456 | 0.2027 | 38.89% |
| Raw VAE latent (64D) | GMM (full) | 0.0706 | 0.1228 | 0.1729 | 39.46% |
| PCA 95% + L2 (27D) | K-Means | 0.0978 | 0.1584 | 0.1943 | 44.32% |
| PCA 95% + L2 (27D) | GMM (full) | 0.0842 | 0.2539 | 0.2704 | **48.36%** |

Without any pretrained weights or labels, VAE + PCA + GMM beats both raw autoencoder clustering (42.93%) and frozen
ImageNet ResNet50 features (46.59%). Most of that gain comes from isolating healthy scans (`notumor`: 96.75% recall),
while the three tumor types still overlap because pixel MSE groups scans by slice orientation and contrast as much as by tumor shape.

## Best Models

| Model | Saved file | Script that creates it | Time (GPU) |
|---|---|---|---|
| Tuned CNN | `02_supervised learning/results/cnn_tuning/tuned_cnn_best.keras` (in git) | `02_supervised learning/cnn_tuning.py` | ~4 h |
| ResNet50, fine-tuned and tuned (224x224) | `04_pretrained_model_finetuning/results/pretrained_resnet50_tuning_224/resnet50_tuned_best.keras` (not in git, 95 MB) | `04_pretrained_model_finetuning/pretrained_resnet50_tuning_224.py` | ~7.5 h |
| Unsupervised (experiment 4) | `03_unsupervised_learning/results/unsupervised_clustering/sota_encoder.keras` (not in git, 6.5 MB) and `sota_clustering.npz` (Gaussian Mixture, in git) | `03_unsupervised_learning/unsupervised_clustering.py` | ~55 min (all four experiments) |

What the scripts need:
- `pretrained_resnet50_tuning_224.py` also needs `pretrained_resnet50_tuning_128.py` and `pretrained_resnet50_128.py` (same folder).
- `unsupervised_clustering.py` needs two saved ResNet50 128 models (not in git): `04_pretrained_model_finetuning/results/pretrained_resnet50_128/resnet50_stage2_fine_tuned_best.keras`
  (from `pretrained_resnet50_128.py`) and `04_pretrained_model_finetuning/results/pretrained_resnet50_128_tuning/resnet50_tuned_best.keras`
  (from `pretrained_resnet50_tuning_128.py`), plus `umap-learn` for the UMAP plots.
- `vae_clustering.py` needs the weights saved by `vae.py` (`03_unsupervised_learning/results/vae/vae_weights.weights.h5`).
- Every script needs `01_data_exploration_preprocessing/data_exploration.py` (seed, class names, data paths),
  `01_data_exploration_preprocessing/preprocessing.py` (cropping, resizing, duplicate removal),
  `utils/model_utils.py` and the dataset in `data/`.
- The ResNet50 script needs an internet connection for the ImageNet weights.

To use a saved model, prepare images the same way as in training:
- Tuned CNN: 128x128, pixels divided by 255.
- ResNet50: 224x224, `keras.applications.resnet50.preprocess_input`.
- Unsupervised: 128x128, `preprocess_input`, the tuned ResNet50 128 backbone (layer `resnet50`), then the encoder on the
  feature maps divided by `scale`, standardized with `scaler_mean` / `scaler_scale`, the most likely Gaussian
  (`means`, `covariances`, `weights`), and `mapping` from cluster to class (all stored in `sota_clustering.npz`).
- Output classes, in order: `glioma`, `meningioma`, `notumor`, `pituitary`.

![alt text](image.png)