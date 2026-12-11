# How to Run

## Setup

```powershell
pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Download the [Kaggle dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) and unzip it into `data/`:

```
data/Training/{glioma, meningioma, notumor, pituitary}
data/Testing/{glioma, meningioma, notumor, pituitary}
```

Run every command from the project folder (the one containing `data/`).
Each script saves its results to a `results/` folder next to it.

## Best Models

| Category | Model | By | Test Accuracy |
|---|---|---|---|
| Supervised | SVM (HOG + LBP + intensity) | Vaishnavi | 92.87% |
| Unsupervised | VAE + PCA + Gaussian Mixture | Daniel | 48.36% |
| Pretrained (SOTA) | ResNet50, fine-tuned and tuned (224x224) | Haripriya | 95.96% |
| Pretrained + unsupervised | ResNet50 features + autoencoder + Gaussian Mixture | Haripriya | 94.38% |

## Data Exploration and Preprocessing – Haripriya

| What it does | Command |
|---|---|
| Class counts, image sizes, duplicates, sample images | `python "01_data_exploration_preprocessing/data_exploration.py"` |
| Crop, resize, remove duplicates, stratified split (used by every script) | `python "01_data_exploration_preprocessing/preprocessing.py"` |

## Supervised

| By | What it does | Command |
|---|---|---|
| Vaishnavi | **SVM** on HOG + LBP + intensity features (best supervised) | `python "02_supervised learning/svm.py"` |
| Haripriya | Baseline CNN | `python "02_supervised learning/simple_cnn.py"` |
| Lamia | CNN tuned with Hyperband (~4 h) | `python "02_supervised learning/cnn_tuning.py"` |
| Lamia | CNN with intensity normalization and stronger augmentation | `python "02_supervised learning/cnn_improved.py"` |
| Lamia | Error analysis of missed gliomas (run `cnn_tuning.py` first) | `python "02_supervised learning/gliomaerror.py"` |

## Unsupervised

| By | What it does | Command |
|---|---|---|
| Chitra | Convolutional autoencoder + Gaussian Mixture clustering | `python "03_unsupervised_learning/autoencoder.py"` |
| Daniel | Variational autoencoder | `python "03_unsupervised_learning/vae.py"` |
| Daniel | **VAE + PCA + Gaussian Mixture** (best unsupervised; run `vae.py` first) | `python "03_unsupervised_learning/vae_clustering.py"` |
| Daniel | VAE encoder as feature extractor, VAE data augmentation | `python "03_unsupervised_learning/vae_downstream_experiments.py"` |

## Pretrained Models (SOTA)

| By | What it does | Command |
|---|---|---|
| Haripriya | Compares 4 ImageNet models on validation data | `python "04_pretrained_model_finetuning/model_screening.py"` |
| Haripriya | ResNet50 frozen, fine-tuned and from scratch (128x128) | `python "04_pretrained_model_finetuning/pretrained_resnet50_128.py"` |
| Haripriya | Same at 224x224 | `python "04_pretrained_model_finetuning/pretrained_resnet50_224.py"` |
| Haripriya | ResNet50 random search (128x128, ~5 h) | `python "04_pretrained_model_finetuning/pretrained_resnet50_tuning_128.py"` |
| Haripriya | **ResNet50 random search (224x224, ~7.5 h)** (best SOTA) | `python "04_pretrained_model_finetuning/pretrained_resnet50_tuning_224.py"` |
| Haripriya | **ResNet50 features + autoencoder + Gaussian Mixture** (run the 224 tuning first) | `python "03_unsupervised_learning/resnet224_autoencoder_gmm.py"` |
| Abdallah | EfficientNetB0 frozen, fine-tuned and from scratch | `python "04_pretrained_model_finetuning/pretrained_efficientnetb0_128.py"` |
| Abdallah | DenseNet121 frozen, fine-tuned and from scratch | `python "04_pretrained_model_finetuning/pretrained_densenet121_128.py"` |
| Abdallah | EfficientNetB0 optimization: frozen BN, selective BN, reduce LR | `python "04_pretrained_model_finetuning/optimize_efficientnetb0_scratch_frozen_bn.py"` (also `_selective_bn.py`, `_reduce_lr.py`) |
| Abdallah | Test evaluation of the optimized models | `python "04_pretrained_model_finetuning/evaluate_efficientnetb0_scratch_frozen_bn.py"` (also `_reduce_lr.py`) |
| Abdallah | Comparison tables and batch-norm check | `python "04_pretrained_model_finetuning/compare_baseline_models.py"` (also `compare_efficientnet_optimization_*.py`, `diagnose_efficientnet_bn.py`) |

Pretrained models need internet for the ImageNet weights. The long runs were done on a Kaggle GPU.

## Demo – Haripriya

| What it does | Command |
|---|---|
| Runs the four best models on the test set and saves comparison plots (~1 min) | `python "05_demo/demo_best_models.py"` |
| Streamlit app: Overview, Model Comparison, Model Prediction | `streamlit run "05_demo/app.py"` |
