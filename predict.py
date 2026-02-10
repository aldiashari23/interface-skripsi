# predictor.py
import os
import pickle
import numpy as np
from typing import Dict, Any, List
from functools import lru_cache

import fasttext
from tensorflow import keras
from tensorflow.keras.preprocessing.sequence import pad_sequences

from config import CONFIG
from utils import clean_text, clean_text_batch, get_sequence_embeddings


# ============================================================
#                      LOADER SECTION
# ============================================================

def _load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)


@lru_cache(maxsize=1)
def load_label_map() -> Dict[int, str]:
    """Memuat label_map hanya 1x."""
    return _load_pkl(CONFIG["label_map_path"])


@lru_cache(maxsize=2)
def load_tokenizer(scenario: str):
    """Memuat tokenizer sesuai skenario (baseline/overteks)."""
    path = CONFIG["tokenizers"][scenario]
    return _load_pkl(path)


@lru_cache(maxsize=1)
def load_ft_model():
    """Memuat model FastText (untuk smote) hanya satu kali."""
    if not CONFIG["fasttext"]["use_ft_runtime"]:
        return None

    path = CONFIG["fasttext"]["path"]
    abs_path = os.path.abspath(path)

    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"FastText .bin tidak ditemukan: {abs_path}")

    return fasttext.load_model(abs_path)


# ============================================================
#                    MODEL RUNNER CLASS
# ============================================================

class ModelRunner:
    """
    Runner untuk prediksi model:
    scenario: baseline | overteks | smote
    variant : v1 | v2 | v3
    """

    def __init__(self, scenario: str, variant: str, max_len: int = None):
        scenario = scenario.lower()
        variant = variant.lower()

        # Validasi
        models = CONFIG["models"]
        if scenario not in models or variant not in models[scenario]:
            raise ValueError(f"Model tidak ditemukan: {scenario}/{variant}")

        # ----- field -----
        self.scenario = scenario
        self.variant = variant
        self.max_len = max_len or CONFIG["default_max_len"]
        self.label_map = load_label_map()

        # ----- load keras model -----
        model_path = models[scenario][variant]
        self.model = keras.models.load_model(model_path, compile=False)

        # ----- baseline / overteks -----
        if scenario in ("baseline", "overteks"):
            self.kind = "tokenizer_embedding"
            self.tokenizer = load_tokenizer(scenario)
            self.ft_model = None
            self.ft_dim = None

        # ----- smote -----
        else:
            self.kind = "sequence_embedding"
            self.ft_model = load_ft_model()
            self.ft_dim = CONFIG["fasttext"]["embedding_dim"]

    # ========================================================
    #                     PREDICT ONE
    # ========================================================
    def predict_one(self, raw_text: str, top_k: int = 3) -> Dict[str, Any]:
        text = clean_text(raw_text)

        if self.kind == "tokenizer_embedding":
            seq = self.tokenizer.texts_to_sequences([text])
            seq = pad_sequences(seq, maxlen=self.max_len, padding="post",
                                truncating="post")
            probs = self.model.predict(seq, verbose=0)[0]

        else:
            X = get_sequence_embeddings(
                [text], self.ft_model, self.ft_dim, max_len=self.max_len
            )
            probs = self.model.predict(X, verbose=0)[0]

        probs = np.asarray(probs).flatten()
        idx = int(np.argmax(probs))

        # top-k
        top_idx = np.argsort(probs)[-top_k:][::-1]
        top_predictions = [
            {"language": self.label_map[i], "confidence": float(probs[i] * 100)}
            for i in top_idx
        ]

        return {
            "text": text,
            "predicted_language": self.label_map[idx],
            "confidence": float(probs[idx] * 100),
            "top_predictions": top_predictions,
        }

    # ========================================================
    #                     ENCODE BATCH
    # ========================================================
    def encode_batch(self, texts: List[str]):
        texts = clean_text_batch(texts)

        if self.kind == "tokenizer_embedding":
            seqs = self.tokenizer.texts_to_sequences(texts)
            return pad_sequences(
                seqs,
                maxlen=self.max_len,
                padding="post",
                truncating="post"
            )

        return get_sequence_embeddings(
            texts, self.ft_model, self.ft_dim, max_len=self.max_len
        )

    # ========================================================
    #                     PREDICT BATCH
    # ========================================================
    def predict_probs_batch(self, texts: List[str]):
        X = self.encode_batch(texts)
        probs = self.model.predict(X, verbose=0)
        return np.asarray(probs)


# ============================================================
#               FACTORY (get_runner) — CACHED
# ============================================================

@lru_cache(maxsize=16)
def get_runner(scenario: str, variant: str) -> ModelRunner:
    """Factory untuk menghasilkan ModelRunner sesuai skenario+varian."""
    return ModelRunner(scenario, variant)
