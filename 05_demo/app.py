# -*- coding: utf-8 -*-
"""
@author: Haripriya Gounalan
Web demo of our four best models, three pages (sidebar):
  Overview         - dataset, data exploration, preprocessing and the stratified split
  Model Comparison - metrics of the four models, side-by-side plots, detail of one model
  Model Prediction - the four models predict a test image or an upload; sample images of every class
Model Comparison reads 05_demo/results/model_scores.npz and comparison_metrics.csv: run demo_best_models.py once first.
Run (from the project folder):  streamlit run "05_demo/app.py"
"""

import hashlib
import os
import sys

import streamlit as st

st.set_page_config(page_title="Brain Tumor MRI Classifier", page_icon=":material/neurology:", layout="wide")

with st.spinner("Loading Keras and torch (first start only, about 30 s)..."):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from demo_utils import (MODEL_KEYS, MODEL_NAMES, RESNET_DIR, RESULTS_DIR, UNSUP_DIR, available_keys, crop_rectangle,
                            decode_upload, gradcam, load_models, predict, preprocess_image)
    import cv2
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from PIL import Image
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score, roc_curve
    from sklearn.model_selection import train_test_split
    from data_exploration import SEED, classes, testing_folder_path, training_folder_path

GREEN, GREEN_LT, INK, MUTED, ORANGE = "#2E6B5A", "#E3F0EC", "#15262B", "#5B6B70", "#B4531C"
SPLIT_COLORS = {"Train": "#5E9C86", "Validation": "#E2C46A", "Test": "#C9774F"}
CLASS_COLORS = ["#C9774F", "#E2C46A", "#5E9C86", "#3C6E8F"]
SHORT = {"svm": "SVM", "vae": "VAE + PCA + GMM", "resnet": "ResNet50 fine-tuned", "resnet_unsup": "ResNet50 + AE + GMM"}
TYPE = {"svm": "Supervised · HOG + LBP + intensity features · 128 x 128",
        "vae": "Unsupervised · no labels, no pretrained weights · 128 x 128",
        "resnet": "Supervised · ImageNet ResNet50 fine-tuned, Keras Tuner · 224 x 224",
        "resnet_unsup": "ResNet50 + Unsupervised · clustering of the fine-tuned ResNet50 features · 224 x 224"}
GROUP = {"svm": "Our models", "vae": "Our models",                     # how the models are grouped on the pages
         "resnet": "State of the art (pretrained ResNet50)", "resnet_unsup": "State of the art (pretrained ResNet50)"}
LEARNING = {k: TYPE[k].split(" · ")[0] for k in TYPE}                 # Supervised / Unsupervised
ICONS = {"svm": "line_axis", "vae": "bubble_chart", "resnet": "stacks", "resnet_unsup": "hub"}   # Material Symbols
LABELS = {"glioma": "glioma", "meningioma": "meningioma", "notumor": "no tumor", "pituitary": "pituitary"}

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
st.markdown(f"""<style>
  .stApp {{background:#F7F8F8;}}
  section[data-testid="stSidebar"] {{background:#FFFFFF; border-right:1px solid #E6E8EB;}}
  div[data-testid="stVerticalBlockBorderWrapper"] {{background:#FFFFFF; border-radius:12px;}}
  .stButton button[kind="primary"] {{background:{GREEN}; border:none;}}
  section[data-testid="stSidebar"] .stButton button {{justify-content:flex-start; font-size:1rem;}}
  section[data-testid="stSidebar"] .stButton button[kind="tertiary"]:hover {{background:{GREEN_LT}; color:{INK};}}
  .kicker {{color:{GREEN}; font-weight:700; letter-spacing:2px; font-size:0.85rem;}}
  .kpi {{font-size:1.9rem; font-weight:800; color:{INK}; line-height:1.1;}}
  .muted {{color:{MUTED}; font-size:0.9rem;}}
  table.t {{width:100%; border-collapse:collapse; font-size:0.92rem;}}
  table.t th {{text-align:right; color:{INK}; border-bottom:2px solid #DCE6E6; padding:6px 8px;}}
  table.t td {{text-align:right; padding:7px 8px; border-bottom:1px solid #EEF2F2;}}
  table.t th:first-child, table.t td:first-child {{text-align:left;}}
  table.t tr.best td {{background:{GREEN_LT}; color:{GREEN}; font-weight:700;}}
  .low {{color:{ORANGE};}}
  .tag {{border:1px solid {GREEN}; color:{GREEN}; border-radius:10px; padding:1px 8px; font-size:0.75rem;}}
  .tag.u {{border-color:{MUTED}; color:{MUTED};}}
  table.t tr.group td {{text-align:left; color:{GREEN}; font-weight:700; font-size:0.75rem; letter-spacing:1.5px;
                       padding-top:12px; border-bottom:none;}}
  .bar {{display:flex; align-items:center; gap:8px; margin:5px 0; font-size:0.88rem;}}
  .bar .name {{width:85px; text-align:right; color:{INK};}}
  .bar .track {{flex:1; background:#EEF2F2; border-radius:4px; height:16px;}}
  .bar .fill {{background:{GREEN}; height:16px; border-radius:4px;}}
  .bar .val {{width:52px; font-weight:600;}}
  .pill {{display:inline-block; background:#F1F4F4; border-radius:8px; padding:6px 14px; font-weight:700; margin:8px 0;}}
</style>""", unsafe_allow_html=True)


# ============================================================
# Data (cached)
# ============================================================
@st.cache_resource(show_spinner="Loading the saved models (first time only)...")
def get_models():
    return load_models()


@st.cache_data(show_spinner="Reading the dataset folders...")
def dataset_summary():
    """Files per class, image sizes / color modes, duplicates (same MD5 rule as preprocessing.py) and the 80/20 split."""
    raw, kept, removed, sizes, modes = {}, {}, [], set(), {}
    for split, path in [("Train", training_folder_path), ("Test", testing_folder_path)]:
        raw[split], kept[split], seen = {}, [], {}
        for label, folder in enumerate(classes):
            files = sorted(os.listdir(os.path.join(path, folder)))
            raw[split][folder] = len(files)
            for name in files:
                file = os.path.join(path, folder, name)
                md5 = hashlib.md5(open(file, "rb").read()).hexdigest()
                if md5 in seen:
                    removed.append(split)
                    continue
                seen[md5] = name
                kept[split].append(label)
                with Image.open(file) as img:                                 # header only: fast
                    sizes.add(img.size)
                    modes[img.mode] = modes.get(img.mode, 0) + 1
    y = np.array(kept["Train"])
    idx_train, idx_val = train_test_split(np.arange(len(y)), test_size=0.20, stratify=y, random_state=SEED)
    split = pd.DataFrame({"Train": np.bincount(y[idx_train]), "Validation": np.bincount(y[idx_val]),
                          "Test": np.bincount(kept["Test"])}, index=classes)
    return pd.DataFrame(raw), split, pd.Series(removed).value_counts(), sizes, modes


@st.cache_data
def model_results():
    """Per model: test predictions, scores and metrics (from the files saved by demo_best_models.py)."""
    path, csv = os.path.join(RESULTS_DIR, "model_scores.npz"), os.path.join(RESULTS_DIR, "comparison_metrics.csv")
    if not (os.path.exists(path) and os.path.exists(csv)):
        return None
    saved, table = np.load(path), pd.read_csv(csv, index_col=0)
    y, out = saved["test_labels"], {}
    for key in MODEL_KEYS:
        if f"{key}_test" not in saved:
            continue
        scores = saved[f"{key}_test"]
        pred = scores.argmax(1)
        precision, recall, f1, _ = precision_recall_fscore_support(y, pred, zero_division=0)
        out[key] = {"pred": pred, "scores": scores, "kind": str(saved[f"{key}_kind"]),
                    "metrics": table.loc[MODEL_NAMES[key]], "precision": precision, "recall": recall, "f1": f1,
                    "auc": np.mean([roc_auc_score(y == c, scores[:, c]) for c in range(len(classes))])}
    return y, out


def history(key):
    """Epoch history (ResNet50: best tuning trial; ResNet50 + AE + GMM: autoencoder), None for SVM and VAE."""
    if key == "resnet":
        best = pd.read_csv(os.path.join(RESNET_DIR, "keras_tuner_results.csv"), dtype={"Trial ID": str})
        trial = best.sort_values("Val_Loss").iloc[0]["Trial ID"]
        csv = os.path.join(RESNET_DIR, "random_search_resnet50_224", f"trial_{trial}", "history.csv")
    else:
        csv = os.path.join(UNSUP_DIR, "autoencoder_history.csv") if key == "resnet_unsup" else ""
    return pd.read_csv(csv) if os.path.exists(csv) else None


def test_image(folder, k):
    """k-th file of a class in the Testing folder (as cv2 reads it)."""
    files = sorted(os.listdir(os.path.join(testing_folder_path, folder)))
    return cv2.imread(os.path.join(testing_folder_path, folder, files[k])), files[k]


# ============================================================
# Small building blocks
# ============================================================
def header(kicker, title, note=""):
    st.markdown(f"<div class='kicker'>{kicker.upper()}</div>", unsafe_allow_html=True)
    st.title(title)
    if note:
        st.markdown(f"<div class='muted'>{note}</div>", unsafe_allow_html=True)


def kpi(column, value, label, icon=""):
    """Stat card; icon = a Material Symbols name (line icon in the app's green), e.g. "database"."""
    icon = (f"<span style=\"font-family:'Material Symbols Rounded';font-size:34px;color:{GREEN};padding-right:14px;"
            f"margin-right:14px;border-right:1px solid #DCE6E6\">{icon}</span>") if icon else ""
    with column.container(border=True):
        st.markdown(f"<div style='display:flex;align-items:center'>{icon}<div><div class='kpi' style='color:{GREEN}'>"
                    f"{value}</div><div class='muted'>{label}</div></div></div>", unsafe_allow_html=True)


def card(column, title, fig=None, note=""):
    box = column.container(border=True)
    box.markdown(f"#### {title}")
    if note:
        box.caption(note)
    if fig is not None:
        box.pyplot(fig)
    return box


def bars(table, colors, percent=False, figsize=(7, 3.4)):
    """Grouped bars: rows of the table on the x axis, one bar per column, value on top."""
    fig, ax = plt.subplots(figsize=figsize)
    width = 0.8 / len(table.columns)
    for i, col in enumerate(table.columns):
        b = ax.bar(np.arange(len(table)) + (i - (len(table.columns) - 1) / 2) * width, table[col], width,
                   label=col, color=colors[col] if isinstance(colors, dict) else colors[i])
        ax.bar_label(b, labels=[f"{v:.1%}" if percent else f"{v:,}" for v in table[col]], fontsize=7, padding=2)
    ax.set_xticks(range(len(table)), table.index)
    if percent:
        ax.set_ylim(0, 1.1)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(frameon=False, fontsize=8, ncol=len(table.columns), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    plt.tight_layout()
    return fig


def matrix_plot(y, pred, figsize=(4, 3.4), percent=False):
    m = confusion_matrix(y, pred, labels=range(len(classes)))
    fig, ax = plt.subplots(figsize=figsize)
    data = m / m.sum(1, keepdims=True) if percent else m
    sns.heatmap(data, annot=m, fmt="d", cmap=sns.light_palette(GREEN, as_cmap=True), cbar=False, ax=ax,
                xticklabels=[LABELS[c] for c in classes], yticklabels=[LABELS[c] for c in classes])
    ax.set(xlabel="Predicted class", ylabel="True class")
    plt.setp(ax.get_yticklabels(), rotation=0)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")            # long class names do not overlap
    plt.tight_layout()
    return fig


def score_bars(scores, kind, predicted):
    """Horizontal bars of one model's scores per class (HTML); the predicted class is highlighted."""
    rows = ""
    for c, s in enumerate(scores):
        value = f"{round(s * 3)}" if kind == "votes" else f"{s:.1%}"
        weight = "font-weight:800" if c == predicted else ""
        rows += (f"<div class='bar'><span class='name'>{LABELS[classes[c]]}</span><div class='track'>"
                 f"<div class='fill' style='width:{s * 100:.1f}%;opacity:{1 if c == predicted else 0.35}'></div></div>"
                 f"<span class='val' style='{weight}'>{value}</span></div>")
    note = "<div class='muted' style='font-size:0.75rem'>duels won (one-vs-one, out of 3)</div>" if kind == "votes" else ""
    return rows + note


# ============================================================
# Page 1: Overview
# ============================================================
def page_overview():
    header("Project overview", "Brain Tumor MRI Classification")
    raw, split, removed, sizes, modes = dataset_summary()
    c = st.columns(4)
    kpi(c[0], f"{raw.values.sum():,}", "MRI scans", "database")
    kpi(c[1], f"{split.values.sum():,}", "cleaned", "description")
    kpi(c[2], len(classes), "classes", "stacks")
    kpi(c[3], f"{split['Test'].sum():,}", "test scans", "monitoring")

    st.markdown("### Training MRI sample images")
    rng = np.random.default_rng(SEED)
    picks = [(folder := rng.choice(classes), rng.choice(os.listdir(os.path.join(training_folder_path, folder))))
             for _ in range(12)]
    cols = st.columns(6)
    for i, (folder, name) in enumerate(picks):
        img = cv2.imread(os.path.join(training_folder_path, folder, name))
        cols[i % 6].image(cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (256, 256)), caption=LABELS[folder],
                          use_container_width=True)                       # same square size: even grid

    st.markdown("### Data exploration")
    left, right = st.columns([1.4, 1])
    card(left, "Images per class (before preprocessing)", bars(raw, SPLIT_COLORS), "Classes are nearly balanced")
    with right.container(border=True):
        st.markdown("#### What we found")
        st.markdown(f"- **{removed.sum()} duplicate files** (Train {removed.get('Train', 0)}, Test {removed.get('Test', 0)})\n"
                    f"- **{len(sizes)} different image sizes**, from {min(sizes)[0]} x {min(sizes)[1]} to "
                    f"{max(sizes)[0]} x {max(sizes)[1]}\n"
                    f"- **Mixed color modes**: " + ", ".join(f"{m} {n:,}" for m, n in modes.items()) + "\n"
                    "- **Black margins** around most brains")

    st.markdown("### Preprocessing")
    steps = [("Remove duplicates", "MD5 fingerprint"), ("RGB", "3 channels, BGR -> RGB"),
             ("Crop", "black margins removed"), ("Resize", "128 x 128 / 224 x 224"), ("Scale", "per model input")]
    cols = st.columns(len(steps))
    for col, (i, (name, note)) in zip(cols, enumerate(steps, 1)):
        kpi(col, f"{i}", f"<b style='color:{INK}'>{name}</b><br>{note}")
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for i, folder in enumerate(classes):
        img = test_image(folder, 0)[0]
        x, y, w, h = crop_rectangle(img)
        axes[0, i].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[0, i].add_patch(patches.Rectangle((x, y), w, h, fill=False, edgecolor=GREEN, lw=2, ls="--"))
        axes[0, i].set_title(f"{LABELS[folder]} · original {img.shape[1]} x {img.shape[0]}", fontsize=10)
        axes[1, i].imshow(preprocess_image(img)[1])
        axes[1, i].set_title("preprocessed 224 x 224", fontsize=10)
    for ax in axes.flat:
        ax.axis("off")
    plt.tight_layout()
    card(st, "Before vs after (dashed box = region kept by the crop)", fig)

    st.markdown("### Stratified split")
    left, right = st.columns([1.4, 1])
    card(left, "Images per class after the split", bars(split, SPLIT_COLORS),
         "Training folder split 80 / 20 (stratified, seed 42); Testing folder kept untouched")
    with right.container(border=True):
        st.markdown("#### Share of each class")
        share = (split / split.sum()).map(lambda v: f"{v:.1%}")
        share.index = [LABELS[c] for c in classes]
        st.table(share)
        st.caption("Stratification keeps the same class mix in every split.")


# ============================================================
# Page 2: Model Comparison
# ============================================================
def page_comparison():
    header("Model comparison", "Our Four Best Models", "Same 1,584 test scans for every model")
    loaded = model_results()
    if loaded is None:
        st.info('Run the demo script once from the project folder:  `python -u "05_demo/demo_best_models.py"`')
        return
    y, res = loaded
    keys = list(res)
    best = max(keys, key=lambda k: res[k]["metrics"]["Test accuracy"])

    def tag(k):
        return f"<span class='tag{'' if LEARNING[k] == 'Supervised' else ' u'}'>{LEARNING[k]}</span>"

    rows = "".join(
        (f"<tr class='group'><td colspan='10'>{GROUP[k].upper()}</td></tr>"
         if i == 0 or GROUP[k] != GROUP[keys[i - 1]] else "")
        + f"<tr class='{'best' if k == best else ''}'><td><b>{SHORT[k]}</b></td><td>{tag(k)}</td>"
        + "".join(f"<td>{res[k]['metrics'][m]:.2%}</td>" for m in ("Train accuracy", "Validation accuracy", "Test accuracy"))
        + f"<td>{res[k]['metrics']['Test macro F1']:.4f}</td>"
        + "".join(f"<td class='{'low' if r < 0.8 and k != best else ''}'>{r:.1%}</td>" for r in res[k]["recall"])
        + "</tr>" for i, k in enumerate(keys))
    with st.container(border=True):
        st.markdown("#### Overall performance")
        st.markdown("<table class='t'><tr><th>Model</th><th>Learning</th><th>Train</th><th>Validation</th><th>Test</th><th>Macro F1</th>"
                    + "".join(f"<th>Recall {LABELS[c]}</th>" for c in classes) + f"</tr>{rows}</table>",
                    unsafe_allow_html=True)

    left, right = st.columns(2)
    acc = pd.DataFrame({m: [res[k]["metrics"][f"{m} accuracy"] for k in keys] for m in SPLIT_COLORS},
                       index=[SHORT[k].replace(" + ", "\n+ ", 1) for k in keys])
    card(left, "Accuracy per split", bars(acc, SPLIT_COLORS, percent=True))
    recall = pd.DataFrame({LABELS[c]: [res[k]["recall"][i] for k in keys] for i, c in enumerate(classes)},
                          index=acc.index)
    card(right, "Recall per class (test)", bars(recall, CLASS_COLORS, percent=True))

    st.markdown("### Confusion matrices (test)")
    for col, k in zip(st.columns(len(keys)), keys):
        card(col, SHORT[k], matrix_plot(y, res[k]["pred"], figsize=(3.6, 3.2), percent=True),
             f"{GROUP[k].split(' (')[0]} · {LEARNING[k]} · test accuracy {res[k]['metrics']['Test accuracy']:.2%}")

    st.markdown("### Detailed model performance")
    key = st.segmented_control("Model", keys, format_func=SHORT.get, default=best, label_visibility="collapsed") or best
    r = res[key]
    with st.container(border=True):
        c = st.columns([1.6, 1, 1, 1, 1])
        c[0].markdown(f"<div class='kpi' style='font-size:1.4rem'>{SHORT[key]}</div>"
                      f"<div class='muted'>{GROUP[key]} · {TYPE[key]}</div>", unsafe_allow_html=True)
        for col, (label, value) in zip(c[1:], [("Test accuracy", f"{r['metrics']['Test accuracy']:.2%}"),
                                               ("Validation accuracy", f"{r['metrics']['Validation accuracy']:.2%}"),
                                               ("Macro F1", f"{r['metrics']['Test macro F1']:.4f}"),
                                               ("ROC AUC (macro)", f"{r['auc']:.3f}")]):
            col.markdown(f"<div class='muted'>{label}</div><div class='kpi' style='color:{GREEN}'>{value}</div>",
                         unsafe_allow_html=True)

    c = st.columns(2) + st.columns(2)                                    # 2 x 2 grid: each card wide enough
    card(c[0], "Confusion matrix", matrix_plot(y, r["pred"]))
    with c[2].container(border=True):
        st.markdown("#### Class-wise performance")
        st.markdown("<table class='t'><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th></tr>" + "".join(
            f"<tr><td>{LABELS[x]}</td><td>{r['precision'][i]:.3f}</td><td>{r['recall'][i]:.3f}</td>"
            f"<td>{r['f1'][i]:.3f}</td></tr>" for i, x in enumerate(classes)) + "</table>", unsafe_allow_html=True)
    h = history(key)
    if h is None:
        card(c[3], "Training curves", note="No epochs: the SVM is fitted in one step; the saved VAE bundle has no history.")
    else:
        fig, ax = plt.subplots(figsize=(4, 3.4))
        metric = "accuracy" if "accuracy" in h else "loss"
        ax.plot(h[metric], color=GREEN, label=f"Train {metric}")
        ax.plot(h[f"val_{metric}"], color="#E2A93B", label=f"Validation {metric}")
        ax.set(xlabel="Epoch", ylabel="Accuracy" if metric == "accuracy" else "Autoencoder MSE loss")
        ax.legend(frameon=False)
        plt.tight_layout()
        card(c[3], "Training curves", fig)
    fig, ax = plt.subplots(figsize=(4, 3.4))
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y == i, r["scores"][:, i])
        ax.plot(fpr, tpr, color=CLASS_COLORS[i], label=f"{LABELS[cls]} (AUC {roc_auc_score(y == i, r['scores'][:, i]):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#BBBBBB")
    ax.set(xlabel="False positive rate", ylabel="True positive rate")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    plt.tight_layout()
    card(c[1], "ROC curves", fig)


# ============================================================
# Page 3: Model Prediction
# ============================================================
def result_cards(out, i, true_label, per_row=2):
    """One card per model: predicted class with ✓ / ✗ and the scores per class."""
    keys = [k for k in MODEL_KEYS if k in out]
    cols = [col for _ in range(0, len(keys), per_row) for col in st.columns(per_row)]
    for col, key in zip(cols, keys):
        pred, scores, kind = out[key][0][i], out[key][1][i], out[key][2]
        mark = "" if true_label is None else (f" <span style='color:{GREEN}'>✓</span>" if pred == true_label
                                              else f" <span style='color:{ORANGE}'>✗</span>")
        with col.container(border=True):
            st.markdown(f"<div style='display:flex;align-items:center;gap:12px'><span style=\"font-family:"
                        f"'Material Symbols Rounded';font-size:40px;color:{GREEN}\">{ICONS[key]}</span><div><b>"
                        f"{SHORT[key]}</b><br><span class='muted'>{GROUP[key].split(' (')[0]} · {LEARNING[key]}</span>"
                        f"</div></div>"
                        f"<span class='pill'>Predicted: {LABELS[classes[pred]]}{mark}</span>"
                        + score_bars(scores, kind, pred), unsafe_allow_html=True)


def gradcam_section(name):
    """Grad-CAM of the fine-tuned ResNet50 for the predicted image: MRI, heatmap and overlay side by side."""
    stored = st.session_state.get("gradcam")
    if not stored or stored[0] != name:
        return
    _, image, (predicted, prob, heatmap, overlay) = stored
    st.markdown("### Where ResNet50 looked (Grad-CAM)")
    with st.container(border=True):
        st.markdown(f"<span class='muted'>Regions that drove ResNet50's prediction "
                    f"<b>{LABELS[classes[predicted]]}</b> ({prob:.1%}): red = most important, blue = ignored.</span>",
                    unsafe_allow_html=True)
        for col, img, caption in zip(st.columns(3), (image, heatmap, overlay),
                                     ("MRI (224 x 224)", "Grad-CAM heatmap", "Heatmap over the MRI")):
            col.image(img, caption=caption, use_container_width=True)


def page_prediction():
    header("Model prediction", "Model Prediction")
    left, right = st.columns([1, 1.7], gap="large")
    img, true_label, name = None, None, None
    with left.container(border=True):
        source = st.radio("Image source", ["Pick a test image", "Upload an MRI image"], horizontal=True)
        if source == "Upload an MRI image":
            upload = st.file_uploader("Brain MRI image", type=["jpg", "jpeg", "png"])
            if upload is not None:
                img, name = decode_upload(upload.getvalue()), upload.name
                if img is None:
                    st.error("This file could not be read as an image.")
        else:
            c1, c2 = st.columns(2)
            folder = c1.selectbox("True class", classes, format_func=LABELS.get)
            files = sorted(os.listdir(os.path.join(testing_folder_path, folder)))
            filename = c2.selectbox("Test image", files)
            img, true_label, name = cv2.imread(os.path.join(testing_folder_path, folder, filename)), \
                classes.index(folder), f"{folder}/{filename}"
        if img is not None:
            small, large = preprocess_image(img)
            c1, c2 = st.columns(2)
            c1.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption=f"Original ({img.shape[1]} x {img.shape[0]})")
            c2.image(large, caption="Preprocessed (224 x 224)")
            if st.button("Predict", icon=":material/play_circle:", type="primary", use_container_width=True):
                with st.spinner("The four models are predicting..."):
                    st.session_state["prediction"] = (name, predict(get_models(), small[None], large[None], batch_size=1))
                    st.session_state["gradcam"] = (name, large, gradcam(get_models()["resnet"], large))
    with right:
        st.markdown("<h3 style='padding-top:0;margin-top:-1.2rem'>Prediction results</h3>", unsafe_allow_html=True)   # level with the left card
        stored = st.session_state.get("prediction")
        if stored and stored[0] == name:
            result_cards(stored[1], 0, true_label)
        else:
            st.info("Pick or upload an image, then press **Predict**.")

    gradcam_section(name)

    st.markdown("### Sample images of every class")
    n = st.slider("Test images per class", 1, 6, 3)
    if st.button(f"Predict {n * len(classes)} random sample images"):
        rng = np.random.default_rng()                                    # no seed: new test images on every click
        picked = [(c, *test_image(folder, k)) for c, folder in enumerate(classes)
                  for k in rng.choice(len(os.listdir(os.path.join(testing_folder_path, folder))), n, replace=False)]
        prepared = [preprocess_image(p[1]) for p in picked]
        with st.spinner("Predicting the sample images..."):
            out = predict(get_models(), np.stack([p[0] for p in prepared]), np.stack([p[1] for p in prepared]))
        st.session_state["samples"] = (picked, [p[1] for p in prepared], out)
    if "samples" in st.session_state:
        picked, images, out = st.session_state["samples"]
        keys = [k for k in MODEL_KEYS if k in out]
        for start in range(0, len(picked), 6):
            for col, i in zip(st.columns(6), range(start, min(start + 6, len(picked)))):
                label = picked[i][0]
                lines = "".join(f"<div style='color:{GREEN if out[k][0][i] == label else ORANGE};font-size:0.8rem'>"
                                f"{'✓' if out[k][0][i] == label else '✗'} {SHORT[k]}: {LABELS[classes[out[k][0][i]]]}</div>"
                                for k in keys)
                with col.container(border=True):
                    st.image(images[i], use_container_width=True)
                    st.markdown(f"**True: {LABELS[classes[label]]}**<br><span class='muted'>{picked[i][2]}</span>"
                                f"{lines}", unsafe_allow_html=True)


# ============================================================
# Sidebar navigation
# ============================================================
PAGES = {"Overview": (page_overview, ":material/home:"), "Model Comparison": (page_comparison, ":material/bar_chart:"),
         "Model Prediction": (page_prediction, ":material/search:")}
with st.sidebar:
    st.markdown(f"## :material/neurology: BTMC\n<div class='muted'>Brain Tumor MRI Classifier</div>",
                unsafe_allow_html=True)
    st.divider()
    if st.session_state.get("page") not in PAGES:
        st.session_state["page"] = next(iter(PAGES))
    page = st.session_state["page"]
    for name, (_, icon) in PAGES.items():
        if st.button(name, key=name, icon=icon, use_container_width=True,
                     type="primary" if page == name else "tertiary"):
            st.session_state["page"] = name
            st.rerun()
    st.divider()
    st.caption("COMP263 · Group 5 · Deep Learning")
    missing = [SHORT[k] for k in MODEL_KEYS if k not in available_keys()]
    if missing:
        st.warning("Saved model files not found for: " + ", ".join(missing))

PAGES[page][0]()
