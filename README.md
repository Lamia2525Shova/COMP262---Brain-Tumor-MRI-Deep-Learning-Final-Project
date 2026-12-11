# COMP263 – Brain Tumor MRI Classification (Group 5)

Classifying brain MRI images into 4 classes: glioma, meningioma, pituitary, no tumor.
We compare supervised learning, unsupervised learning and state-of-the-art (SOTA) pretrained models.

## Group Members

| Member | Category | Model |
|---|---|---|
| Vaishnavi Aju | Supervised | SVM |
| Lamia Alam Shova | Supervised | CNN |
| Chitra Savaj | Unsupervised | Autoencoder |
| Daniel Augusto Ramirez Duenas | Unsupervised | Variational Autoencoder |
| Haripriya Gounalan | SOTA | ResNet50, ResNet50 + unsupervised, data exploration and preprocessing, demo app |
| Abdallah Fardin Divkar | SOTA | EfficientNetB0, DenseNet121 |

## Dataset

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Kaggle):
7,200 images. Download it and unzip into `data/` in the project root:

```
data/Training/{glioma, meningioma, notumor, pituitary}
data/Testing/{glioma, meningioma, notumor, pituitary}
```

Every script preprocesses the images the same way (`01_data_exploration_preprocessing/preprocessing.py`):
crop to the brain, resize (128x128 or 224x224), remove 187 duplicates, scale pixels, and split the training
images 80/20 (stratified) into train (4,343) and validation (1,086). Test set: 1,584 images.

## Setup

Python 3.13. A GPU is recommended.

```powershell
pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Results

All models are tested on the same 1,584 test images.

| Category | Best Model | Train | Val | Test | Macro F1 |
|---|---|---|---|---|---|
| Supervised | SVM (HOG + LBP + intensity features) | 99.95% | 96.87% | 92.87% | 92.67% |
| Unsupervised | VAE + PCA + Gaussian Mixture | 47.64% | 47.05% | 48.36% | 46.04% |
| SOTA | ResNet50, fine-tuned and tuned (224x224) | 99.75% | 98.99% | **95.96%** | 95.86% |
| SOTA + unsupervised | ResNet50 features + autoencoder + Gaussian Mixture | 97.72% | 97.33% | 94.38% | 94.26% |

- **VAE + PCA + GMM** is our best fully unsupervised model: no labels and no pretrained weights.
- **ResNet50 features + autoencoder + GMM** is a second SOTA model: the clustering is unsupervised, but it uses
  features from the ResNet50 that was fine-tuned with labels.
- Clusters are named after a class with the Hungarian method (training labels).

## How to Run

Run from the project root (the folder containing `data/`):

| Step | Command |
|---|---|
| Data exploration | `python "01_data_exploration_preprocessing/data_exploration.py"` |
| Supervised | `python "02_supervised learning/svm.py"` |
| Unsupervised | `python "03_unsupervised_learning/vae.py"`, then `vae_clustering.py` |
| SOTA | `python "04_pretrained_model_finetuning/pretrained_resnet50_tuning_224.py"` |
| SOTA + unsupervised | `python "03_unsupervised_learning/resnet224_autoencoder_gmm.py"` |
| Demo (all 4 models) | `python "05_demo/demo_best_models.py"` |
| Demo app | `streamlit run "05_demo/app.py"` |

Long runs (the ResNet50 scripts) were done on a Kaggle GPU: see [RUN_INSTRUCTIONS.md](RUN_INSTRUCTIONS.md).

## Demo App

Three pages, built with Streamlit:

**Overview** – the dataset, preprocessing steps and stratified split.

![Overview page](05_demo/screenshots/overview.jpg)

**Model Comparison** – the four best models side by side: metrics, recall per class, confusion matrices, ROC curves.

![Model Comparison page](05_demo/screenshots/model_comparison.jpg)

**Model Prediction** – pick or upload an MRI and see what each model predicts.

![Model Prediction page](05_demo/screenshots/model_prediction.jpg)
