# app.py
import os, time
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import pandas as pd
from flask import Flask, render_template, request

# Headless backend utk matplotlib (dipakai saat plot confusion)
import matplotlib
matplotlib.use("Agg")

# ==== impor dari modul baru ====
from predict import get_runner, load_label_map
from utils import ( 
    get_sequence_embeddings, 
    standardize_y_true as _standardize_y_true,
    inverse_label_map as _inverse_label_map,
    plot_confusion as _plot_confusion,
    build_classification_report,
    clean_text_batch
)


app = Flask(__name__)

# ====== ROUTE: PREDIKSI / ======
@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    form = {"text": "", "scenario": "baseline", "variant": "v1"}
    if request.method == "POST":
        form["text"] = request.form.get("text", "")
        form["scenario"] = request.form.get("scenario", "baseline")
        form["variant"]  = request.form.get("variant", "v1")

        runner = get_runner(form["scenario"], form["variant"])
        result = runner.predict_one(form["text"], top_k=3)

    return render_template("index.html", result=result, form=form)

# ====== STORAGE ======
app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# ====== ROUTE: EVALUASI DATASET /dataset ======
@app.route("/dataset", methods=["GET", "POST"])
def dataset():
    """
    Halaman upload untuk evaluasi dataset:
      - scenario: baseline | overteks | smote
      - variant : v1 | v2 | v3
      - file    : hanya CSV dengan kolom 'text' dan 'label'
    """
    ctx = {"report": None, "cm_img": None}
    form_default = {"text": "", "scenario": "baseline", "variant": "v1"}

    if request.method == "POST":
        scenario = (request.form.get("scenario") or "baseline").lower()
        variant  = (request.form.get("variant") or "v1").lower()
        f = request.files.get("file")

        # Validasi awal
        if not f or f.filename == "":
            return render_template(
                "dataset.html",
                error="❌ Silakan pilih file dataset.",
                form=form_default,
                **ctx
            )

        if not f.filename.lower().endswith(".csv"):
            return render_template(
                "dataset.html",
                error="❌ Format file tidak didukung. Harap unggah file CSV.",
                form=form_default,
                **ctx
            )

        # Simpan file upload
        safe_name = f"{int(time.time())}_{f.filename}"
        fpath = os.path.join(app.config["UPLOAD_FOLDER"], safe_name)
        f.save(fpath)

        # Siapkan runner & label map
        runner = get_runner(scenario, variant)
        label_map = load_label_map()
        n_classes = len(label_map)

        try:
            # Baca CSV
            df = pd.read_csv(fpath, encoding="utf-8-sig")
            df.columns = df.columns.str.strip().str.lower()
            required = {"text", "label"}
            if not required.issubset(set(df.columns)):
                return render_template(
                    "dataset.html",
                    error=f"❌ CSV harus punya kolom {required}. Kolom ditemukan: {list(df.columns)}",
                    form=form_default,
                    **ctx
                )

            raw_texts = df["text"].astype(str).tolist()
            texts = clean_text_batch(raw_texts)  
            df["text_clean"] = texts
            y_true_idx = _standardize_y_true(df["label"].tolist(), label_map)

            # Prediksi
            if scenario == "smote":
                # encode sequence FastText runtime
                X = get_sequence_embeddings(
                    texts, runner.ft_model, runner.ft_dim, max_len=runner.max_len
                )
                probs = runner.model.predict(X, verbose=0)
                y_pred_idx = np.argmax(probs, axis=1)
            else:
                probs = runner.predict_probs_batch(texts)
                y_pred_idx = np.argmax(probs, axis=1)

            # Evaluasi (samakan panjang bila perlu)
            n = min(len(y_true_idx), len(y_pred_idx))
            y_true_idx, y_pred_idx = y_true_idx[:n], y_pred_idx[:n]

            report = build_classification_report(
                y_true_idx, y_pred_idx, n_classes, label_map
            )

            # Simpan confusion matrix ke /static
            plot_name = f"cm_{int(time.time())}.png"
            # Pastikan folder static ada
            static_dir = app.static_folder or os.path.join(os.path.dirname(__file__), "static")
            os.makedirs(static_dir, exist_ok=True)
            plot_path = os.path.join(static_dir, plot_name)

            _plot_confusion(y_true_idx, y_pred_idx, label_map, plot_path, normalize=True)
            # === PREVIEW 10 DATA & PREDIKSI ===
            preview_df = df.head(10).copy()
            preview_texts = preview_df["text_clean"].astype(str).tolist()
            preview_labels = preview_df["label"].astype(str).tolist()   # ← label asli

            preview_rows = []

            # Prediksi ulang 10 kalimat
            if scenario == "smote":
                X_prev = get_sequence_embeddings(
                    preview_texts, runner.ft_model, runner.ft_dim, max_len=runner.max_len
                )
                probs_prev = runner.model.predict(X_prev, verbose=0)
            else:
                probs_prev = runner.predict_probs_batch(preview_texts)

            pred_idx_preview = np.argmax(probs_prev, axis=1)

            for i, text in enumerate(preview_texts):
                pred_lang = label_map[int(pred_idx_preview[i])]
                true_lang = label_map[int(preview_labels[i])]
                conf = float(np.max(probs_prev[i]) * 100)
                
                preview_rows.append({
                    "text": text,
                    "true_label": true_lang,       # ← label asli
                    "pred_language": pred_lang,    # ← prediksi model
                    "confidence": round(conf, 2),
                    "status": "✓" if pred_lang == true_lang else "✗"   # ← benar/salah
                })


            ctx.update({
                "report": report,
                "cm_img": plot_name,
                "rows": int(n),
                "scenario": scenario,
                "variant": variant,
                "preview_rows": preview_rows  
            })
            return render_template("dataset.html", form=form_default, **ctx)

        except Exception as e:
            return render_template(
                "dataset.html",
                error=f"Terjadi kesalahan saat memproses file: {e}",
                form=form_default,
                **ctx
            )

    # GET → tampilkan halaman kosong
    return render_template("dataset.html", form=form_default, **ctx)

if __name__ == "__main__":
    app.run(debug=True)
