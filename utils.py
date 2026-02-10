# preprocessing.py
import re
import unicodedata
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

def clean_text(text: str) -> str:
    text = re.sub(r'@\w+', '', text or "")
    text = re.sub(r'#\w+', '', text)
    text = re.sub(r'http\S+|www\.\S+|\[URL\]', '', text)
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('utf-8', 'ignore')
    text = re.sub(r'\s+', ' ', text).strip()
    return text.lower()

def clean_text_batch(texts):
    return [clean_text(t) for t in texts]

def get_sequence_embeddings(texts, ft_model, dim, max_len=100):
    sequences = []
    for text in texts:
        words = text.split()
        word_vecs = []
        for w in words[:max_len]:
            word_vecs.append(ft_model.get_word_vector(w))
        if len(word_vecs) < max_len:
            pad = max_len - len(word_vecs)
            word_vecs.extend([np.zeros(dim, dtype=np.float32)] * pad)
        sequences.append(np.asarray(word_vecs, dtype=np.float32))
    return np.asarray(sequences, dtype=np.float32)

def inverse_label_map(label_map: dict):
    return {v: k for k, v in label_map.items()}

def standardize_y_true(labels, label_map):
    """terima list/Series label (string/numeric) → indeks (int) sesuai label_map"""
    inv = {v: k for k, v in label_map.items()}
    y_idx = []
    for v in labels:
        if isinstance(v, (int, np.integer)):
            y_idx.append(int(v))
        else:
            y_idx.append(int(inv[str(v).strip().lower()]))
    return np.array(y_idx, dtype=int)

def plot_confusion(y_true, y_pred, label_map, out_path, normalize=True):
    labels = [label_map[i] for i in range(len(label_map))]
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    if normalize:
        with np.errstate(all="ignore"):
            cm_norm = cm / cm.sum(axis=1, keepdims=True)
        cm_show = np.nan_to_num(cm_norm)
        value_fmt = lambda i, j: f"{cm[i,j]:d}\n{cm_show[i,j]*100:.1f}%"
        cbar_label = "Row-normalized (%)"
    else:
        cm_show = cm
        value_fmt = lambda i, j: f"{cm[i,j]:d}"
        cbar_label = "Count"

    fig, ax = plt.subplots(figsize=(16, 12), dpi=180)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#fcfcff")

    im = ax.imshow(cm_show, cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.ax.set_ylabel(cbar_label, rotation=270, va="bottom", fontsize=12)

    ax.set_xticks(np.arange(len(labels)), labels=labels, fontsize=10, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(labels)), labels=labels, fontsize=10)
    ax.set_xlabel("Predicted label", fontsize=13, labelpad=10)
    ax.set_ylabel("True label", fontsize=13, labelpad=10)
    ax.set_title("Confusion Matrix", fontsize=18, pad=12)

    ax.set_xticks(np.arange(-.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.7)
    ax.tick_params(which="minor", bottom=False, left=False)

    thresh = (cm_show.max() if cm_show.size else 0) * 0.6
    for i in range(cm_show.shape[0]):
        for j in range(cm_show.shape[1]):
            val_str = value_fmt(i, j)
            ax.text(
                j, i, val_str,
                ha="center", va="center", fontsize=8.5,
                color="white" if cm_show[i, j] > thresh else "black"
            )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)

def build_classification_report(y_true_idx, y_pred_idx, n_classes, label_map):
    return classification_report(
        y_true_idx, y_pred_idx,
        labels=list(range(n_classes)),
        target_names=[label_map[i] for i in range(n_classes)],
        zero_division=0
    )
