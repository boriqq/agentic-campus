"""Fine-tuning IndoBERT-v2, Temperature Scaling Calibration, dan Baseline SVM.

Pipeline Fase 1:
1. Melatih baseline TF-IDF (1,2-gram) + LinearSVC pada train.csv dan evaluasi di test.csv.
2. Fine-tune indobenchmark/indobert-base-p1 pada train.csv (validasi di val.csv,
   simpan checkpoint terbaik berdasarkan val F1-macro, evaluasi final di test.csv).
3. Post-Hoc Calibration (Temperature Scaling) pada logits val.csv dengan
   scipy.optimize.minimize (minimalkan NLL / cross-entropy).
4. Evaluasi kalibrasi (ECE, NLL, rata-rata confidence saat benar vs salah) pada
   test.csv sebelum vs sesudah Temperature Scaling.
5. Menyimpan:
   - models/indobert_sentimen_v2/ (model, tokenizer, calibration.json)
   - eval_results/fase1_metrics.json
   - eval_results/fase1_errors.csv
   - eval_results/fase1_calibration_cm.png
"""

from __future__ import annotations

import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from torch.utils.data import Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

# Pastikan root proyek ada di sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import (
    BATCH_SIZE,
    CALIBRATION_PATH,
    CONFIDENCE_THRESHOLD,
    EPOCHS,
    FASE1_ERRORS_PATH,
    FASE1_METRICS_PATH,
    FASE1_PLOT_PATH,
    GRAD_ACCUM,
    ID2LABEL,
    LABEL2ID,
    LABELS,
    LEARNING_RATE,
    MAX_LEN,
    MODEL_DIR,
    PRETRAINED_MODEL_NAME,
    SEED,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
    VAL_DATA_PATH,
    WARMUP_RATIO,
    WEIGHT_DECAY,
    ensure_directories,
)


def set_global_seed(seed: int = SEED) -> None:
    """Mengunci seluruh RNG agar eksperimen reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    set_seed(seed)


class SentimentDataset(Dataset):
    """PyTorch Dataset untuk teks ulasan mahasiswa dan label sentimen."""

    def __init__(self, encodings: dict[str, list[Any]], labels: list[int]) -> None:
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = int(self.labels[idx])
        return item


def compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, Any]:
    """Menghitung metrik klasifikasi standar (Accuracy, F1-macro, per-class, CM)."""
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(LABELS))),
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS))))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "per_class": {
            label: {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1_score": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }
            for label in LABELS
        },
        "confusion_matrix": cm.tolist(),
    }


def compute_nll(
    logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0
) -> float:
    """Menghitung Negative Log-Likelihood (cross-entropy) pada logits berskala T."""
    scaled_logits = logits / float(temperature)
    log_probs = log_softmax(scaled_logits, axis=1)
    nll = -np.mean(log_probs[np.arange(len(labels)), labels])
    return float(nll)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Mengoptimalkan skalar Temperature T > 0 pada logits val.csv (minimalkan NLL)."""

    def objective(t_arr: np.ndarray) -> float:
        return compute_nll(val_logits, val_labels, temperature=float(t_arr[0]))

    result = minimize(
        objective,
        x0=np.array([1.0], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(0.05, 20.0)],
    )
    if not result.success:
        # Fallback ke Nelder-Mead pada domain log(T) jika L-BFGS-B tidak konvergen
        res_nm = minimize(
            lambda log_t: compute_nll(
                val_logits, val_labels, temperature=float(np.exp(log_t[0]))
            ),
            x0=np.array([0.0], dtype=np.float64),
            method="Nelder-Mead",
        )
        return float(np.exp(res_nm.x[0]))
    return float(result.x[0])


def compute_ece(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 10
) -> tuple[float, list[dict[str, Any]]]:
    """Menghitung Expected Calibration Error (ECE) dan statistik tiap bin."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_samples = len(labels)
    bin_stats: list[dict[str, Any]] = []

    for i in range(n_bins):
        bin_lower = float(bin_boundaries[i])
        bin_upper = float(bin_boundaries[i + 1])
        if i == 0:
            in_bin = (confidences >= bin_lower) & (confidences <= bin_upper)
        else:
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)

        count = int(np.sum(in_bin))
        if count > 0:
            acc_in_bin = float(np.mean(accuracies[in_bin]))
            conf_in_bin = float(np.mean(confidences[in_bin]))
            gap = abs(acc_in_bin - conf_in_bin)
            ece += (count / n_samples) * gap
        else:
            acc_in_bin = 0.0
            conf_in_bin = 0.0
            gap = 0.0

        bin_stats.append(
            {
                "bin_lower": bin_lower,
                "bin_upper": bin_upper,
                "bin_center": (bin_lower + bin_upper) / 2.0,
                "count": count,
                "accuracy": acc_in_bin,
                "avg_confidence": conf_in_bin,
                "gap": gap,
            }
        )

    return float(ece), bin_stats


def compute_confidence_stats(
    probs: np.ndarray, labels: np.ndarray
) -> dict[str, Any]:
    """Menghitung rata-rata confidence keseluruhan, saat benar, dan saat salah."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    correct_mask = predictions == labels
    wrong_mask = ~correct_mask

    mean_correct = float(np.mean(confidences[correct_mask])) if np.any(correct_mask) else 0.0
    mean_wrong = float(np.mean(confidences[wrong_mask])) if np.any(wrong_mask) else 0.0

    below_thresh = confidences < CONFIDENCE_THRESHOLD
    errors_caught = int(np.sum(wrong_mask & below_thresh))

    return {
        "mean_confidence_all": float(np.mean(confidences)),
        "mean_confidence_correct": mean_correct,
        "mean_confidence_wrong": mean_wrong,
        "confidence_separation_gap": float(mean_correct - mean_wrong),
        "n_correct": int(np.sum(correct_mask)),
        "n_wrong": int(np.sum(wrong_mask)),
        "n_below_threshold": int(np.sum(below_thresh)),
        "n_wrong_flagged_manual_review": errors_caught,
    }


def train_svm_baseline(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> dict[str, Any]:
    """Melatih baseline TF-IDF (1,2-gram) + LinearSVC pada split yang sama persis."""
    y_train = train_df["label_manual"].map(LABEL2ID).to_numpy()
    y_val = val_df["label_manual"].map(LABEL2ID).to_numpy()
    y_test = test_df["label_manual"].map(LABEL2ID).to_numpy()

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LinearSVC(random_state=SEED)),
        ]
    )
    pipeline.fit(train_df["teks"].tolist(), y_train)

    val_preds = pipeline.predict(val_df["teks"].tolist())
    test_preds = pipeline.predict(test_df["teks"].tolist())

    return {
        "model": "TF-IDF (1,2-gram) + LinearSVC",
        "val": compute_classification_metrics(y_val, val_preds),
        "test": compute_classification_metrics(y_test, test_preds),
    }


def _plot_reliability_panel(
    ax: plt.Axes,
    bin_stats: list[dict[str, Any]],
    title: str,
    ece: float,
    nll: float,
    temperature: float,
) -> None:
    """Menggambar satu panel Reliability Diagram."""
    centers = [b["bin_center"] for b in bin_stats]
    widths = [b["bin_upper"] - b["bin_lower"] for b in bin_stats]
    accs = [b["accuracy"] for b in bin_stats]
    confs = [b["avg_confidence"] for b in bin_stats]
    counts = [b["count"] for b in bin_stats]

    # Garis kalibrasi ideal
    ax.plot([0, 1], [0, 1], linestyle="--", color="#4B5563", linewidth=1.3, label="Perfect Calibration")

    for center, width, acc, conf, cnt in zip(centers, widths, accs, confs, counts):
        if cnt == 0:
            continue
        bar_w = width * 0.85
        # Bar akurasi aktual
        ax.bar(
            center,
            acc,
            width=bar_w,
            color="#2563EB",
            alpha=0.82,
            edgecolor="#1E3A8A",
            linewidth=0.8,
        )
        # Bar gap kalibrasi (overconfidence / underconfidence)
        if conf > acc:
            ax.bar(
                center,
                conf - acc,
                bottom=acc,
                width=bar_w,
                color="#EF4444",
                alpha=0.35,
                edgecolor="#B91C1C",
                hatch="//",
                linewidth=0.8,
            )
        elif acc > conf:
            ax.bar(
                center,
                acc - conf,
                bottom=conf,
                width=bar_w,
                color="#10B981",
                alpha=0.30,
                edgecolor="#047857",
                hatch="..",
                linewidth=0.8,
            )
        ax.text(
            center,
            max(acc, conf) + 0.015,
            f"n={cnt}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color="#1F2937",
            fontweight="semibold",
        )

    # Legend handles eksplisit agar warna & hatch tampil akurat
    legend_handles = [
        Line2D([0], [0], linestyle="--", color="#4B5563", linewidth=1.3, label="Perfect Calibration"),
        Patch(facecolor="#2563EB", edgecolor="#1E3A8A", alpha=0.82, label="Accuracy per Bin"),
        Patch(facecolor="#EF4444", edgecolor="#B91C1C", alpha=0.35, hatch="//", label="Overconfidence Gap"),
        Patch(facecolor="#10B981", edgecolor="#047857", alpha=0.30, hatch="..", label="Underconfidence Gap"),
    ]

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.09)
    ax.set_xlabel("Confidence (Predicted Probability)", fontsize=10)
    ax.set_ylabel("Empirical Accuracy", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(handles=legend_handles, loc="upper left", fontsize=8.2, framealpha=0.92)

    summary_text = f"T = {temperature:.4f}\nECE = {ece:.4f}\nNLL = {nll:.4f}"
    ax.text(
        0.96,
        0.06,
        summary_text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F9FAFB", edgecolor="#9CA3AF"),
    )


def save_evaluation_figure(
    cm: np.ndarray,
    bin_stats_before: list[dict[str, Any]],
    bin_stats_after: list[dict[str, Any]],
    ece_before: float,
    nll_before: float,
    ece_after: float,
    nll_after: float,
    temperature: float,
    output_path: Path,
) -> None:
    """Menyimpan plot gabungan Confusion Matrix + Reliability Diagram (sebelum vs sesudah)."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6), dpi=200)

    # Panel 1: Confusion Matrix
    ax_cm = axes[0]
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = ax_cm.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

    tick_marks = np.arange(len(LABELS))
    ax_cm.set_xticks(tick_marks)
    ax_cm.set_yticks(tick_marks)
    ax_cm.set_xticklabels([lbl.capitalize() for lbl in LABELS], fontsize=10)
    ax_cm.set_yticklabels([lbl.capitalize() for lbl in LABELS], fontsize=10)
    ax_cm.set_xlabel("Predicted Label", fontsize=10)
    ax_cm.set_ylabel("True Label", fontsize=10)
    ax_cm.set_title("Confusion Matrix — IndoBERT-v2 (Test Set)", fontsize=11, fontweight="bold", pad=10)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            pct = cm_norm[i, j] * 100.0
            text_color = "white" if cm_norm[i, j] > 0.55 else "#111827"
            ax_cm.text(
                j,
                i,
                f"{val}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=10,
                fontweight="bold",
            )

    # Panel 2: Reliability Diagram Sebelum Kalibrasi
    _plot_reliability_panel(
        axes[1],
        bin_stats_before,
        title="Reliability Diagram — Before Calibration",
        ece=ece_before,
        nll=nll_before,
        temperature=1.0,
    )

    # Panel 3: Reliability Diagram Sesudah Temperature Scaling
    _plot_reliability_panel(
        axes[2],
        bin_stats_after,
        title="Reliability Diagram — After Temperature Scaling",
        ece=ece_after,
        nll=nll_after,
        temperature=temperature,
    )

    fig.suptitle(
        "Fase 1 Evaluation — IndoBERT-v2 Sentiment Analysis & Post-Hoc Calibration (UIN SGD Bandung)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def run_training_pipeline() -> dict[str, Any]:
    """Menjalankan seluruh pipeline pelatihan SVM baseline, IndoBERT-v2, dan kalibrasi."""
    ensure_directories()
    set_global_seed(SEED)

    use_cuda = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    print(f"[INFO] Device: {device_name} | fp16: {use_cuda} | SEED: {SEED}")

    # 1. Muat split data hasil audit
    train_df = pd.read_csv(TRAIN_DATA_PATH, encoding="utf-8-sig")
    val_df = pd.read_csv(VAL_DATA_PATH, encoding="utf-8-sig")
    test_df = pd.read_csv(TEST_DATA_PATH, encoding="utf-8-sig")

    y_train = train_df["label_manual"].map(LABEL2ID).to_numpy()
    y_val = val_df["label_manual"].map(LABEL2ID).to_numpy()
    y_test = test_df["label_manual"].map(LABEL2ID).to_numpy()

    print(
        f"[INFO] Split sizes -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}"
    )

    # 2. Latih & evaluasi baseline TF-IDF (1,2-gram) + LinearSVC
    print("[INFO] Melatih baseline TF-IDF (1,2-gram) + LinearSVC...")
    svm_results = train_svm_baseline(train_df, val_df, test_df)
    print(
        f"[SVM Baseline] Test Accuracy: {svm_results['test']['accuracy']:.4f} | "
        f"Test F1-macro: {svm_results['test']['f1_macro']:.4f}"
    )

    # 3. Persiapkan tokenizer & dataset IndoBERT-v2
    print(f"[INFO] Memuat tokenizer & model pretrained: {PRETRAINED_MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_MODEL_NAME)

    train_enc = tokenizer(
        train_df["teks"].tolist(), truncation=True, max_length=MAX_LEN
    )
    val_enc = tokenizer(val_df["teks"].tolist(), truncation=True, max_length=MAX_LEN)
    test_enc = tokenizer(test_df["teks"].tolist(), truncation=True, max_length=MAX_LEN)

    train_ds = SentimentDataset(train_enc, y_train.tolist())
    val_ds = SentimentDataset(val_enc, y_val.tolist())
    test_ds = SentimentDataset(test_enc, y_test.tolist())

    model_config = AutoConfig.from_pretrained(PRETRAINED_MODEL_NAME)
    model_config.num_labels = len(LABELS)
    model_config.id2label = ID2LABEL
    model_config.label2id = LABEL2ID

    model = AutoModelForSequenceClassification.from_pretrained(
        PRETRAINED_MODEL_NAME,
        config=model_config,
    )
    if hasattr(model, "use_kernels"):
        model.use_kernels = False

    def _trainer_compute_metrics(eval_pred: Any) -> dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        return {
            "accuracy": float(accuracy_score(labels, preds)),
            "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
        }

    ckpt_dir = MODEL_DIR / "_checkpoints"
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)

    training_args = TrainingArguments(
        output_dir=str(ckpt_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_only_model=True,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=GRAD_ACCUM,
        num_train_epochs=EPOCHS,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=WARMUP_RATIO,
        fp16=use_cuda,
        logging_strategy="epoch",
        report_to="none",
        seed=SEED,
        data_seed=SEED,
        dataloader_pin_memory=use_cuda,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=_trainer_compute_metrics,
    )

    print("[INFO] Memulai fine-tuning IndoBERT-v2...")
    trainer.train()

    # Simpan model terbaik & tokenizer langsung ke models/indobert_sentimen_v2/
    trainer.save_model(str(MODEL_DIR))
    tokenizer.save_pretrained(str(MODEL_DIR))

    # Ekstrak riwayat metrik per epoch sebelum membersihkan folder checkpoint sementara
    epoch_history = [
        entry for entry in trainer.state.log_history if "eval_f1_macro" in entry
    ]
    best_metric = trainer.state.best_metric
    best_checkpoint = trainer.state.best_model_checkpoint

    # 4. Prediksi logits pada val.csv dan test.csv menggunakan model terbaik
    val_output = trainer.predict(val_ds)
    test_output = trainer.predict(test_ds)

    val_logits = np.asarray(val_output.predictions, dtype=np.float64)
    test_logits = np.asarray(test_output.predictions, dtype=np.float64)

    # Bersihkan folder _checkpoints agar MODEL_DIR rapi
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)

    # 5. Post-Hoc Calibration: Temperature Scaling pada logits val.csv
    n_bins = 10
    val_probs_before = softmax(val_logits, axis=1)
    test_probs_before = softmax(test_logits, axis=1)

    val_nll_before = compute_nll(val_logits, y_val, temperature=1.0)
    val_ece_before, _ = compute_ece(val_probs_before, y_val, n_bins=n_bins)

    optimal_temp = fit_temperature(val_logits, y_val)

    val_probs_after = softmax(val_logits / optimal_temp, axis=1)
    test_probs_after = softmax(test_logits / optimal_temp, axis=1)

    val_nll_after = compute_nll(val_logits, y_val, temperature=optimal_temp)
    val_ece_after, _ = compute_ece(val_probs_after, y_val, n_bins=n_bins)

    test_nll_before = compute_nll(test_logits, y_test, temperature=1.0)
    test_ece_before, bin_stats_before = compute_ece(
        test_probs_before, y_test, n_bins=n_bins
    )

    test_nll_after = compute_nll(test_logits, y_test, temperature=optimal_temp)
    test_ece_after, bin_stats_after = compute_ece(
        test_probs_after, y_test, n_bins=n_bins
    )

    conf_stats_before = compute_confidence_stats(test_probs_before, y_test)
    conf_stats_after = compute_confidence_stats(test_probs_after, y_test)

    # Metrik klasifikasi IndoBERT-v2 (argmax invarian terhadap T > 0)
    val_preds = np.argmax(val_logits, axis=1)
    test_preds = np.argmax(test_logits, axis=1)

    indobert_val_metrics = compute_classification_metrics(y_val, val_preds)
    indobert_test_metrics = compute_classification_metrics(y_test, test_preds)

    # 6. Simpan calibration.json
    calibration_data: dict[str, Any] = {
        "method": "temperature_scaling",
        "temperature": optimal_temp,
        "optimized_on": "val.csv",
        "n_bins": n_bins,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "labels": LABELS,
        "val_metrics": {
            "nll_before": val_nll_before,
            "nll_after": val_nll_after,
            "ece_before": val_ece_before,
            "ece_after": val_ece_after,
        },
        "test_metrics": {
            "nll_before": test_nll_before,
            "nll_after": test_nll_after,
            "ece_before": test_ece_before,
            "ece_after": test_ece_after,
        },
    }
    with open(CALIBRATION_PATH, "w", encoding="utf-8") as f:
        json.dump(calibration_data, f, indent=2, ensure_ascii=False)

    # 7. Simpan daftar kesalahan prediksi di test.csv (eval_results/fase1_errors.csv)
    error_rows: list[dict[str, Any]] = []
    for idx in range(len(test_df)):
        true_id = int(y_test[idx])
        pred_id = int(test_preds[idx])
        if true_id != pred_id:
            row = test_df.iloc[idx]
            conf_raw = float(np.max(test_probs_before[idx]))
            conf_cal = float(np.max(test_probs_after[idx]))
            pred_label = ID2LABEL[pred_id]
            if conf_cal < CONFIDENCE_THRESHOLD:
                rekomendasi = "TINJAU_MANUAL"
            elif pred_label == "negatif":
                rekomendasi = "PERLU_DITINDAK"
            else:
                rekomendasi = "NORMAL"

            error_rows.append(
                {
                    "id": int(row["id"]),
                    "teks": str(row["teks"]),
                    "aspek_layanan": str(row["aspek_layanan"]),
                    "unit_tujuan": str(row["unit_tujuan"]),
                    "dimensi_servqual": str(row["dimensi_servqual"]),
                    "true_label": ID2LABEL[true_id],
                    "pred_label": pred_label,
                    "confidence_raw": round(conf_raw, 4),
                    "confidence_calibrated": round(conf_cal, 4),
                    "prob_negatif": round(float(test_probs_after[idx, 0]), 4),
                    "prob_netral": round(float(test_probs_after[idx, 1]), 4),
                    "prob_positif": round(float(test_probs_after[idx, 2]), 4),
                    "rekomendasi_tindakan": rekomendasi,
                }
            )

    errors_df = pd.DataFrame(error_rows)
    errors_df.to_csv(FASE1_ERRORS_PATH, index=False, encoding="utf-8-sig")

    # 8. Simpan plot Confusion Matrix + Reliability Diagram
    save_evaluation_figure(
        cm=np.array(indobert_test_metrics["confusion_matrix"]),
        bin_stats_before=bin_stats_before,
        bin_stats_after=bin_stats_after,
        ece_before=test_ece_before,
        nll_before=test_nll_before,
        ece_after=test_ece_after,
        nll_after=test_nll_after,
        temperature=optimal_temp,
        output_path=FASE1_PLOT_PATH,
    )

    # 9. Simpan evaluasi lengkap ke eval_results/fase1_metrics.json
    metrics_payload: dict[str, Any] = {
        "seed": SEED,
        "device": device_name,
        "fp16": use_cuda,
        "splits": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "hyperparameters": {
            "pretrained_model": PRETRAINED_MODEL_NAME,
            "max_len": MAX_LEN,
            "batch_size": BATCH_SIZE,
            "grad_accum": GRAD_ACCUM,
            "effective_batch_size": BATCH_SIZE * GRAD_ACCUM,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "warmup_ratio": WARMUP_RATIO,
            "best_val_f1_macro": float(best_metric) if best_metric is not None else None,
            "best_checkpoint": best_checkpoint,
        },
        "svm_baseline": svm_results,
        "indobert_v2": {
            "model": PRETRAINED_MODEL_NAME,
            "val": indobert_val_metrics,
            "test": indobert_test_metrics,
            "epoch_history": epoch_history,
        },
        "calibration": {
            "method": "temperature_scaling",
            "temperature": optimal_temp,
            "n_bins": n_bins,
            "val": {
                "nll_before": val_nll_before,
                "nll_after": val_nll_after,
                "ece_before": val_ece_before,
                "ece_after": val_ece_after,
            },
            "test": {
                "nll_before": test_nll_before,
                "nll_after": test_nll_after,
                "ece_before": test_ece_before,
                "ece_after": test_ece_after,
                "confidence_before": conf_stats_before,
                "confidence_after": conf_stats_after,
                "bin_stats_before": bin_stats_before,
                "bin_stats_after": bin_stats_after,
            },
        },
        "error_analysis": {
            "total_test_samples": int(len(test_df)),
            "total_errors": len(error_rows),
            "error_rate": float(len(error_rows) / len(test_df)),
            "errors_csv": str(FASE1_ERRORS_PATH.relative_to(_PROJECT_ROOT).as_posix()),
        },
    }

    with open(FASE1_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2, ensure_ascii=False)

    return metrics_payload


def _print_summary(metrics: dict[str, Any]) -> None:
    """Menampilkan ringkasan hasil Fase 1 di terminal."""
    splits = metrics["splits"]
    svm_t = metrics["svm_baseline"]["test"]
    bert_v = metrics["indobert_v2"]["val"]
    bert_t = metrics["indobert_v2"]["test"]
    cal = metrics["calibration"]
    cal_t = cal["test"]

    print("\n" + "=" * 72)
    print("RINGKASAN HASIL FASE 1 — INDOBERT-V2 & TEMPERATURE SCALING")
    print("=" * 72)
    print(
        f"Split Data       : train={splits['train']}, val={splits['val']}, test={splits['test']}"
    )
    print(
        f"SVM Baseline Test: Accuracy={svm_t['accuracy']:.4f} | F1-macro={svm_t['f1_macro']:.4f}"
    )
    print(
        f"IndoBERT-v2 Val  : Accuracy={bert_v['accuracy']:.4f} | F1-macro={bert_v['f1_macro']:.4f}"
    )
    print(
        f"IndoBERT-v2 Test : Accuracy={bert_t['accuracy']:.4f} | F1-macro={bert_t['f1_macro']:.4f}"
    )
    print("-" * 72)
    print(f"Optimal Temp (T) : {cal['temperature']:.4f}")
    print(
        f"Test ECE         : Sebelum={cal_t['ece_before']:.4f} -> Sesudah={cal_t['ece_after']:.4f}"
    )
    print(
        f"Test NLL         : Sebelum={cal_t['nll_before']:.4f} -> Sesudah={cal_t['nll_after']:.4f}"
    )
    print(
        "Confidence Raw   : "
        f"Benar={cal_t['confidence_before']['mean_confidence_correct']:.4f} | "
        f"Salah={cal_t['confidence_before']['mean_confidence_wrong']:.4f}"
    )
    print(
        "Confidence Calib : "
        f"Benar={cal_t['confidence_after']['mean_confidence_correct']:.4f} | "
        f"Salah={cal_t['confidence_after']['mean_confidence_wrong']:.4f} "
        f"(Error tertangkap TINJAU_MANUAL < {CONFIDENCE_THRESHOLD}: "
        f"{cal_t['confidence_after']['n_wrong_flagged_manual_review']}/"
        f"{cal_t['confidence_after']['n_wrong']})"
    )
    print("-" * 72)
    print(f"Total Kesalahan di test.csv: {metrics['error_analysis']['total_errors']}/{splits['test']}")
    errors_df = pd.read_csv(FASE1_ERRORS_PATH, encoding="utf-8-sig")
    if not errors_df.empty:
        for _, r in errors_df.iterrows():
            print(
                f"  [id={r['id']}] true={r['true_label']} -> pred={r['pred_label']} "
                f"| conf_raw={r['confidence_raw']:.4f}, conf_cal={r['confidence_calibrated']:.4f} "
                f"({r['rekomendasi_tindakan']}) | {r['teks']}"
            )
    print("=" * 72)


if __name__ == "__main__":
    results = run_training_pipeline()
    _print_summary(results)
