# -*- coding: utf-8 -*-
"""
@author: Haripriya Gounalan
Web front end for the demo, one page per topic (sidebar):
  Home              - project summary and the best result of each approach
  Data Exploration  - sample images, class distribution before / after preprocessing, preprocessing steps
  Model Analytics   - confusion matrix, ROC curve and classification report of one model
  Model Prediction  - PREDICT: all three best models predict an uploaded or chosen image; sample image per class
  Model Comparison  - train / validation / test metrics and side-by-side plots of the three models
Model Analytics and Model Comparison read the files saved by demo_best_models.py (run it once first).
Run (from the project folder):  streamlit run "05_demo/app.py"
"""

import hashlib
import os
import sys

import streamlit as st

# Show the page right away: importing Keras / torch below takes 20-30 s the first time
st.set_page_config(page_title="Brain Tumor MRI Classifier", page_icon="🧠", layout="wide")

with st.spinner("Loading Keras and torch (first start only, about 30 s)..."):
    _here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, _here)
    from demo_utils import (MODEL_COLORS, MODEL_NAMES, RESULTS_DIR, crop_rectangle, decode_upload, load_models,
                            predict, preprocess_image, unsupervised_available)

    import cv2
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from sklearn.metrics import auc, classification_report, confusion_matrix, roc_curve
    from sklearn.model_selection import train_test_split

    from data_exploration import SEED, classes, testing_folder_path, training_folder_path

SPLIT_COLORS = {"Train": "#2A9D8F", "Validation": "#E9C46A", "Test": "#E76F51"}
CLASS_COLORS = ["#E76F51", "#E9C46A", "#2A9D8F", "#3C6E8F"]
SHORT_NAMES = {"cnn": "Tuned CNN", "unsupervised": "Autoencoder + clustering", "resnet": "ResNet50 fine-tuned"}
APPROACH = {"cnn": "Supervised", "unsupervised": "Unsupervised", "resnet": "State of the art"}

st.markdown("""<style>
  .stApp {background:#F7F8FA;}
  section[data-testid="stSidebar"] {background:#FFFFFF; border-right:1px solid #E6E8EB;}
  div[data-testid="stVerticalBlockBorderWrapper"] {background:#FFFFFF; border-radius:12px;}
  section[data-testid="stSidebar"] .stButton button {justify-content:flex-start; padding:0.45rem 0.8rem;
      border-radius:8px; font-size:0.95rem;}
  section[data-testid="stSidebar"] .stButton button p {text-align:left;}
  section[data-testid="stSidebar"] .stButton button[kind="primary"] {background:#EEF0F3; color:#14213D;
      border:none; font-weight:600;}
  section[data-testid="stSidebar"] .stButton button[kind="tertiary"]:hover {background:#F4F5F7; color:#14213D;}
  .kpi-label {font-size:0.85rem; color:#555;}
  .kpi-value {font-size:1.6rem; font-weight:700; color:#222; line-height:1.2;}
  .kpi-note {font-size:0.75rem; color:#888;}
</style>""", unsafe_allow_html=True)


# ============================================================
# Cached data and models
# ============================================================
@st.cache_resource(show_spinner="Loading the saved best models (first time only)...")
def get_models():
    return load_models()


@st.cache_data(show_spinner="Reading the dataset folders...")
def dataset_summary():
    """Image counts before / after preprocessing and the removed duplicates (file hashes only, no decoding).
    Same duplicate rule and split as preprocessing.py and the training scripts."""
    raw, labels, removed = {}, {}, []
    for split, path in [("Train", training_folder_path), ("Test", testing_folder_path)]:
        raw[split], labels[split], seen = {}, [], {}
        for label, folder in enumerate(classes):
            files = sorted(os.listdir(os.path.join(path, folder)))
            raw[split][folder] = len(files)
            for filename in files:
                with open(os.path.join(path, folder, filename), "rb") as file:
                    md5 = hashlib.md5(file.read()).hexdigest()
                if md5 in seen:
                    removed.append({"Split": split, "Class": folder, "Removed file": filename, "Copy of": seen[md5]})
                    continue
                seen[md5] = f"{folder}/{filename}"
                labels[split].append(label)
    train_labels = np.array(labels["Train"])
    idx_train, idx_val = train_test_split(np.arange(len(train_labels)), test_size=0.20, stratify=train_labels,
                                          random_state=SEED)
    after = pd.DataFrame({"Train": np.bincount(train_labels[idx_train], minlength=4),
                          "Validation": np.bincount(train_labels[idx_val], minlength=4),
                          "Test": np.bincount(labels["Test"], minlength=4)}, index=classes)
    return pd.DataFrame(raw), after, pd.DataFrame(removed)


def comparison_table():
    csv = os.path.join(RESULTS_DIR, "comparison_metrics.csv")
    if not os.path.exists(csv):
        return None
    table = pd.read_csv(csv, index_col=0)
    keys = {name: key for key, name in MODEL_NAMES.items()}
    return table.rename(index=keys)


def saved_scores():
    path = os.path.join(RESULTS_DIR, "model_scores.npz")
    return dict(np.load(path)) if os.path.exists(path) else None


def need_demo_run():
    st.info('These results are saved by the demo script. Run it once from the project folder:  \n'
            '`python -u "05_demo/demo_best_models.py"`')


# ============================================================
# Small building blocks
# ============================================================
def kpi(column, label, value, note=""):
    with column.container(border=True):
        st.markdown(f"<div class='kpi-label'>{label}</div><div class='kpi-value'>{value}</div>"
                    f"<div class='kpi-note'>{note}</div>", unsafe_allow_html=True)


def card(column, title, fig=None):
    """White card with a heading and a matplotlib figure."""
    box = column.container(border=True)
    box.markdown(f"#### {title}")
    if fig is not None:
        box.pyplot(fig)
    return box


def clean_axes(ax):
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def grouped_bars(table, colors, ylabel="Number of images", percent=False):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    width = 0.8 / len(table.columns)
    for i, column in enumerate(table.columns):
        bars = ax.bar(np.arange(len(table)) + (i - (len(table.columns) - 1) / 2) * width, table[column], width,
                      label=column, color=colors[column])
        ax.bar_label(bars, labels=[f"{v:.1%}" if percent else f"{v:,}" for v in table[column]], fontsize=7, padding=2)
    ax.set_xticks(range(len(table)), table.index)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, fontsize=8, ncol=len(table.columns), loc="upper center", bbox_to_anchor=(0.5, 1.12))
    clean_axes(ax)
    plt.tight_layout()
    return fig


def probability_chart(ax, scores, kind, predicted, true_label, title):
    """Our prediction-plot style: green bar = true label, blue outline = predicted label."""
    bars = ax.bar(range(len(classes)), scores, color="#C8C8C8")
    if true_label is not None:
        bars[true_label].set_color("green")
    bars[predicted].set_edgecolor("blue")
    bars[predicted].set_linewidth(3)
    if true_label is not None and predicted != true_label:
        bars[predicted].set_facecolor("blue")
    ax.set_xticks(range(len(classes)), [f"{c}\n({i})" for i, c in enumerate(classes)], fontsize=7)
    ax.set_title(title, fontsize=9)
    if kind == "probability":
        ax.set_ylim(0, 1.05)
        ax.set_yticks([])
    else:
        ax.set_ylabel("distance (smaller = closer)", fontsize=7)
    ax.legend(handles=[patches.Patch(color="green", label="True Label"),
                       patches.Patch(facecolor="white", edgecolor="blue", linewidth=2, label="Predicted Label")],
              fontsize=6, loc="upper right")


def result_title(key, predicted, scores, kind):
    detail = f" ({scores[predicted]:.2%})" if kind == "probability" else " (nearest cluster)"
    return f"{SHORT_NAMES[key]}: {classes[predicted]}{detail}"


# ============================================================
# Model cards for the Prediction page
# ============================================================
ICONS = {
    "cnn": """<svg viewBox="0 0 220 140" width="100%" height="130">
      <g fill="#A9C7DB" stroke="#3C6E8F" stroke-width="3">
        <rect x="10" y="25" width="46" height="90" rx="4"/><rect x="18" y="33" width="46" height="90" rx="4"/>
        <rect x="80" y="42" width="34" height="62" rx="4"/><rect x="87" y="49" width="34" height="62" rx="4"/>
        <rect x="140" y="57" width="22" height="36" rx="3"/><rect x="146" y="63" width="22" height="36" rx="3"/></g>
      <g fill="#3C6E8F"><circle cx="198" cy="40" r="8"/><circle cx="198" cy="65" r="8"/>
        <circle cx="198" cy="90" r="8"/><circle cx="198" cy="115" r="8"/></g>
      <g stroke="#555" stroke-width="2"><line x1="67" y1="78" x2="78" y2="78"/><line x1="124" y1="80" x2="138" y2="80"/>
        <line x1="171" y1="81" x2="187" y2="81"/></g></svg>""",
    "unsupervised": """<svg viewBox="0 0 220 140" width="100%" height="130">
      <g fill="none" stroke="#999" stroke-width="2" stroke-dasharray="5 4">
        <ellipse cx="55" cy="40" rx="40" ry="28"/><ellipse cx="160" cy="38" rx="42" ry="27"/>
        <ellipse cx="60" cy="105" rx="42" ry="27"/><ellipse cx="163" cy="103" rx="40" ry="28"/></g>
      <g fill="#E76F51"><circle cx="38" cy="35" r="7"/><circle cx="58" cy="28" r="7"/><circle cx="70" cy="47" r="7"/><circle cx="48" cy="52" r="7"/></g>
      <g fill="#E9C46A"><circle cx="140" cy="32" r="7"/><circle cx="162" cy="25" r="7"/><circle cx="180" cy="42" r="7"/><circle cx="155" cy="50" r="7"/></g>
      <g fill="#2A9D8F"><circle cx="40" cy="100" r="7"/><circle cx="62" cy="92" r="7"/><circle cx="80" cy="110" r="7"/><circle cx="56" cy="118" r="7"/></g>
      <g fill="#B5651D"><circle cx="145" cy="98" r="7"/><circle cx="168" cy="90" r="7"/><circle cx="182" cy="108" r="7"/><circle cx="160" cy="115" r="7"/></g></svg>""",
    "resnet": """<svg viewBox="0 0 220 140" width="100%" height="130">
      <defs><marker id="a" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto">
        <path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
      <g fill="#9ED3CF" stroke="#0B7472" stroke-width="3">
        <rect x="10" y="70" width="38" height="50" rx="5"/><rect x="66" y="70" width="38" height="50" rx="5"/>
        <rect x="122" y="70" width="38" height="50" rx="5"/><rect x="178" y="70" width="32" height="50" rx="5"/></g>
      <g stroke="#555" stroke-width="2.5" fill="none" marker-end="url(#a)">
        <line x1="48" y1="95" x2="63" y2="95"/><line x1="104" y1="95" x2="119" y2="95"/><line x1="160" y1="95" x2="175" y2="95"/>
        <path d="M29,68 C29,25 85,25 85,64"/><path d="M85,68 C85,25 141,25 141,64"/><path d="M141,68 C141,25 194,25 194,64"/></g>
      <g font-family="sans-serif" font-size="12" fill="#0B7472" font-weight="bold">
        <text x="50" y="22">+</text><text x="106" y="22">+</text><text x="162" y="22">+</text></g></svg>""",
}


def model_card(key, result=None, true_label=None):
    """Illustration, model name, and its prediction (or '-' before PREDICT)."""
    if result is None:
        prediction, detail = "&mdash;", "press PREDICT"
    else:
        predicted, scores, kind = result
        verdict = "" if true_label is None else (" &#9989;" if predicted == true_label else " &#10060;")
        prediction = classes[predicted].upper() + verdict
        detail = f"{scores[predicted]:.1%} confidence" if kind == "probability" else "nearest cluster"
    st.markdown(f"""
    <div style="border:1px solid #E3E5E8;border-radius:12px;background:#FFFFFF;padding:16px 18px;margin-bottom:10px">
      {ICONS[key]}
      <div style="font-size:1.15rem;font-weight:700;color:#222;margin-top:8px">{SHORT_NAMES[key]}</div>
      <div style="font-size:0.8rem;color:{MODEL_COLORS[key]};font-weight:600">{APPROACH[key]}</div>
      <div style="font-size:1.35rem;font-weight:700;color:#333;margin-top:10px">{prediction}</div>
      <div style="font-size:0.85rem;color:#666">{detail}</div>
    </div>""", unsafe_allow_html=True)


def model_keys():
    return ["cnn", "unsupervised", "resnet"] if unsupervised_available() else ["cnn", "resnet"]


# ============================================================
# Pages
# ============================================================
def page_home():
    st.title("Brain Tumor MRI Classification")
    st.caption("COMP263 Group 5 · Kaggle Brain Tumor MRI dataset · classes: " + ", ".join(classes))
    raw, after, removed = dataset_summary()
    c = st.columns(4)
    kpi(c[0], "MRI images", f"{raw.values.sum():,}", "Training + Testing folders")
    kpi(c[1], "After preprocessing", f"{after.values.sum():,}", f"{len(removed)} duplicate files removed")
    kpi(c[2], "Classes", "4", "glioma · meningioma · no tumor · pituitary")
    table = comparison_table()
    if table is not None:
        best = table["Test accuracy"].idxmax()
        kpi(c[3], "Best test accuracy", f"{table.loc[best, 'Test accuracy']:.2%}", SHORT_NAMES[best])
    else:
        kpi(c[3], "Best models", "3", "supervised · unsupervised · state of the art")

    st.markdown("### Best model of each approach")
    cols = st.columns(3)
    notes = {"cnn": "Our own CNN, tuned with Keras Tuner Hyperband · 128 x 128",
             "unsupervised": "Tuned ResNet50 features -> conv autoencoder (32-dim) -> Gaussian Mixture · 128 x 128",
             "resnet": "ImageNet ResNet50 fine-tuned, best Keras Tuner random-search trial · 224 x 224"}
    for col, key in zip(cols, ["cnn", "unsupervised", "resnet"]):
        value = f"{table.loc[key, 'Test accuracy']:.2%}" if table is not None and key in table.index else "—"
        kpi(col, f"{APPROACH[key]}: {SHORT_NAMES[key]}", value, "test accuracy · " + notes[key])

    st.markdown("### Pipeline")
    st.markdown("1. **Data exploration**: class balance, image sizes, color modes, duplicates  \n"
                "2. **Preprocessing**: remove duplicates, RGB, crop black margins, resize, stratified 80/20 split  \n"
                "3. **Models**: tuned CNN · autoencoder + clustering · fine-tuned ResNet50  \n"
                "4. **Evaluation**: accuracy, macro F1, confusion matrix, ROC curve on the untouched test set")


def page_data():
    st.title("Data Exploration")
    raw, after, removed = dataset_summary()
    c = st.columns(4)
    kpi(c[0], "Training images", f"{raw['Train'].sum():,}", "before preprocessing")
    kpi(c[1], "Testing images", f"{raw['Test'].sum():,}", "before preprocessing")
    kpi(c[2], "Duplicates removed", f"{len(removed)}",
        f"Train {(removed['Split'] == 'Train').sum()} · Test {(removed['Split'] == 'Test').sum()}")
    kpi(c[3], "Train / Validation / Test", f"{after['Train'].sum():,} / {after['Validation'].sum():,} / "
        f"{after['Test'].sum():,}", "after preprocessing")

    left, right = st.columns(2)
    card(left, "Class distribution before preprocessing", grouped_bars(raw, SPLIT_COLORS))
    card(right, "Class distribution after preprocessing", grouped_bars(after, SPLIT_COLORS))

    split = st.selectbox("Sample images from", ["Training", "Testing"])
    path = training_folder_path if split == "Training" else testing_folder_path
    box = card(st, f"Sample images ({split} folder): original vs preprocessed")
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.6))
    for i, folder in enumerate(classes):
        for j, filename in enumerate(sorted(os.listdir(os.path.join(path, folder)))[:2]):
            img = cv2.imread(os.path.join(path, folder, filename))
            col = 2 * i + j
            axes[0, col].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            axes[0, col].set_title(f"{folder} ({i})\n{img.shape[1]} x {img.shape[0]}", fontsize=9)
            axes[1, col].imshow(preprocess_image(img)[1])
            axes[1, col].set_title("preprocessed 224 x 224", fontsize=8)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    box.pyplot(fig)

    left, right = st.columns([1.3, 1])
    with left.container(border=True):
        st.markdown("#### Preprocessing steps")
        st.table(pd.DataFrame([
            ["Duplicate images", "MD5 fingerprint", "identical files removed"],
            ["Mixed color modes", "cv2.imread()", "every image 3-channel"],
            ["BGR channel order", "cv2.cvtColor()", "RGB"],
            ["Black margins", "crop_img()", "cropped to the brain"],
            ["Different sizes", "cv2.resize(INTER_AREA)", "128 x 128 (CNN) / 224 x 224 (ResNet50)"],
            ["Pixel scaling", "/ 255 or preprocess_input()", "CNN / ResNet50 ImageNet scaling"],
            ["Validation set", "train_test_split(stratify)", "80 / 20 split of Training, seed 42"]],
            columns=["Issue", "Method", "Result"]).set_index("Issue"))
    with right.container(border=True):
        st.markdown("#### Duplicates removed per class")
        st.table(pd.crosstab(removed["Class"], removed["Split"]).reindex(classes, fill_value=0))
    with st.expander(f"All {len(removed)} removed duplicate files"):
        st.dataframe(removed, use_container_width=True, hide_index=True)


def page_analytics():
    st.title("Model Analytics")
    scores, table = saved_scores(), comparison_table()
    if scores is None or table is None:
        need_demo_run()
        return
    keys = [k for k in ["cnn", "unsupervised", "resnet"] if f"{k}_test" in scores]
    key = st.selectbox("Model", keys, format_func=lambda k: f"{APPROACH[k]}: {SHORT_NAMES[k]}")
    m = table.loc[key]
    c = st.columns(5)
    kpi(c[0], "Train accuracy", f"{m['Train accuracy']:.2%}")
    kpi(c[1], "Validation accuracy", f"{m['Validation accuracy']:.2%}")
    kpi(c[2], "Validation macro F1", f"{m['Validation macro F1']:.4f}")
    kpi(c[3], "Test accuracy", f"{m['Test accuracy']:.2%}")
    kpi(c[4], "Test macro F1", f"{m['Test macro F1']:.4f}")

    y_test, s_test = scores["test_labels"], scores[f"{key}_test"]
    y_train, s_train = scores["train_labels"], scores[f"{key}_train"]
    distance = key == "unsupervised" and not np.allclose(s_test.sum(1), 1, atol=1e-3)
    pred = s_test.argmin(1) if distance else s_test.argmax(1)
    if distance:                                          # K-Means style distances: closer = higher score
        s_test, s_train = -s_test, -s_train

    cols = st.columns(3)
    fig, ax = plt.subplots(figsize=(5, 4.3))
    sns.heatmap(confusion_matrix(y_test, pred), annot=True, fmt="d", cmap="Blues", ax=ax,     # same as plot_confusion
                xticklabels=classes, yticklabels=classes, cbar_kws={"label": "Number of test images"})
    ax.set(xlabel="Predicted label", ylabel="True label")
    plt.setp(ax.get_yticklabels(), rotation=0)
    plt.tight_layout()
    card(cols[0], "Confusion Matrix", fig)

    fig, ax = plt.subplots(figsize=(5, 4.3))
    for c_idx, name in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_test == c_idx, s_test[:, c_idx])
        ax.plot(fpr, tpr, color=CLASS_COLORS[c_idx], label=f"Test {name} (AUC = {auc(fpr, tpr):.3f})")
    fpr, tpr, _ = roc_curve(np.eye(4)[y_train].ravel(), s_train.ravel())
    ax.plot(fpr, tpr, "--", color="green", label=f"Train micro-avg (AUC = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#3B3B98", label="Random Guess")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    card(cols[1], "ROC Curve", fig)

    report = pd.DataFrame(classification_report(y_test, pred, target_names=classes, output_dict=True)).T
    report.loc["accuracy", ["precision", "recall"]] = report.loc["accuracy", "f1-score"]
    fig, ax = plt.subplots(figsize=(5, 4.3))
    sns.heatmap(report[["precision", "recall", "f1-score"]].astype(float), annot=True, fmt=".3f", cmap="Blues", ax=ax)
    plt.tight_layout()
    card(cols[2], "Classification Report", fig)


def page_prediction():
    st.title("Model Prediction")
    _, middle, _ = st.columns([1, 2, 1])
    clicked = middle.button("🔍  PREDICT", type="primary", use_container_width=True)

    left, right = st.columns([1, 1.6], gap="large")
    img_bgr, true_label, name = None, None, None
    with left.container(border=True):
        source = st.radio("Image source", ["Pick a test image", "Upload an MRI image"], horizontal=True)
        if source == "Upload an MRI image":
            upload = st.file_uploader("Brain MRI image", type=["jpg", "jpeg", "png"])
            if upload is not None:
                img_bgr, name = decode_upload(upload.getvalue()), upload.name
                if img_bgr is None:
                    st.error("This file could not be read as an image.")
        else:
            c1, c2 = st.columns(2)
            folder = c1.selectbox("True class", classes)
            filename = c2.selectbox("Test image", sorted(os.listdir(os.path.join(testing_folder_path, folder))))
            img_bgr = cv2.imread(os.path.join(testing_folder_path, folder, filename))
            true_label, name = classes.index(folder), f"{folder}/{filename}"
        if img_bgr is not None:
            img_128, img_224 = preprocess_image(img_bgr)
            x, y, w, h = crop_rectangle(img_bgr)
            fig, axes = plt.subplots(1, 2, figsize=(6, 3.2))
            axes[0].imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            axes[0].add_patch(patches.Rectangle((x, y), w, h, fill=False, edgecolor="#2A9D8F", linewidth=2,
                                                linestyle="--"))
            axes[0].set_title(f"Original ({img_bgr.shape[1]} x {img_bgr.shape[0]})", fontsize=10)
            axes[1].imshow(img_224)
            axes[1].set_title("Preprocessed (224 x 224)", fontsize=10)
            for ax in axes:
                ax.set_xticks([])
                ax.set_yticks([])
            plt.tight_layout()
            st.pyplot(fig)

    if clicked:
        if img_bgr is None:
            st.toast("Upload or pick an image first.")
        else:
            with st.spinner("All three models are predicting..."):
                st.session_state["prediction"] = (name, predict(get_models(), img_128[None], img_224[None], batch_size=1))
    stored = st.session_state.get("prediction")
    results = stored[1] if stored and stored[0] == name else {}

    with right:
        keys = model_keys()
        for column, key in zip(st.columns(len(keys)), keys):
            with column:
                result = (results[key][0][0], results[key][1][0], results[key][2]) if key in results else None
                model_card(key, result, true_label)
                if result is not None:
                    fig, ax = plt.subplots(figsize=(3.6, 2.8))
                    probability_chart(ax, result[1], result[2], result[0], true_label,
                                      f"Predicted: {classes[result[0]]}")
                    clean_axes(ax)
                    plt.tight_layout()
                    st.pyplot(fig)

    # ---- the same sample image of each class, predicted by every model ----
    st.markdown("### Sample image of each class: probability distribution of every model")
    sample_files = {"glioma": "Te-gl_5.jpg", "meningioma": "Te-me_5.jpg",       # test image 5 of each class
                    "notumor": "Te-no_5.jpg", "pituitary": "Te-pi_5.jpg"}
    if st.button("Predict sample images (test image 5 of each class)"):
        samples = [cv2.imread(os.path.join(testing_folder_path, folder, sample_files[folder])) for folder in classes]
        prepared = [preprocess_image(img) for img in samples]
        with st.spinner("Predicting the sample images..."):
            st.session_state["samples"] = (np.stack([p[1] for p in prepared]),
                                           predict(get_models(), np.stack([p[0] for p in prepared]),
                                                   np.stack([p[1] for p in prepared]), batch_size=4))
    if "samples" in st.session_state:
        images, out = st.session_state["samples"]
        keys = [k for k in ["cnn", "unsupervised", "resnet"] if k in out]
        fig, axes = plt.subplots(len(classes), 1 + len(keys), figsize=(4 * (1 + len(keys)), 3.4 * len(classes)))
        for i in range(len(classes)):
            axes[i, 0].imshow(images[i])
            axes[i, 0].set_xticks([])
            axes[i, 0].set_yticks([])
            axes[i, 0].set_xlabel(f"{classes[i]} ({i})", fontsize=10)
            for j, key in enumerate(keys, start=1):
                predicted, scores, kind = out[key][0][i], out[key][1][i], out[key][2]
                probability_chart(axes[i, j], scores, kind, predicted, i, result_title(key, predicted, scores, kind))
                axes[i, j].title.set_color("#1E8449" if predicted == i else "#C0392B")
        fig.suptitle("Predicted Images and Probability Distributions", fontsize=15)
        plt.tight_layout()
        with st.container(border=True):
            st.pyplot(fig)


def page_comparison():
    st.title("Model Comparison")
    table = comparison_table()
    if table is None:
        need_demo_run()
        return
    with st.container(border=True):
        st.markdown("#### Train / validation / test metrics")
        shown = table.rename(index=lambda k: f"{APPROACH[k]}: {SHORT_NAMES[k]}")
        st.dataframe(shown.style.format({c: "{:.4f}" if "F1" in c else "{:.2%}" for c in shown.columns}),
                     use_container_width=True)
    plots = [("comparison_metrics.png", "Train, validation and test scores"),
             ("confusion_matrices_side_by_side.png", "Confusion matrices"),
             ("training_curves_side_by_side.png", "Training vs validation curves"),
             ("predictions_side_by_side.png", "Predictions on the same test images")]
    for filename, title in plots:
        if os.path.exists(os.path.join(RESULTS_DIR, filename)):
            with st.container(border=True):
                st.markdown(f"#### {title}")
                st.image(os.path.join(RESULTS_DIR, filename), use_container_width=True)


# ============================================================
# Sidebar navigation
# ============================================================
PAGES = {"🏠  Home": page_home, "📊  Data Exploration": page_data, "📈  Model Analytics": page_analytics,
         "🔍  Model Prediction": page_prediction, "⚖️  Model Comparison": page_comparison}
with st.sidebar:
    st.markdown("""<div style="background:#14213D;border-radius:10px;padding:18px;text-align:center;color:white">
      <div style="font-size:2.2rem">🧠</div>
      <div style="font-weight:800;font-size:1.3rem;letter-spacing:2px">BTMC</div>
      <div style="font-size:0.65rem;opacity:0.8">BRAIN TUMOR MRI CLASSIFIER</div></div>""", unsafe_allow_html=True)
    st.write("")
    if "page" not in st.session_state:
        st.session_state["page"] = next(iter(PAGES))
    for name in PAGES:                                    # clickable menu items; the open page is highlighted
        if st.button(name, key=f"nav_{name}", use_container_width=True,
                     type="primary" if st.session_state["page"] == name else "tertiary"):
            st.session_state["page"] = name
            st.rerun()
    page = st.session_state["page"]
    st.divider()
    st.caption("COMP263 Group 5 · Deep Learning")
    if not unsupervised_available():
        st.warning("Unsupervised model files not found: run `03_unsupervised_learning/unsupervised_clustering.py`.")

PAGES[page]()
