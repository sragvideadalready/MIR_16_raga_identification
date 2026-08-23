# src/temporal_baseline/evaluate.py
#
# Canonical segment-level baseline evaluator. Deliberately contains NO
# track-aggregation code at all -- track aggregation is a separate
# downstream model/experiment (temporal_track_aggregation), not part of
# the baseline, per section 2/4 of the project spec.
#
# Fixes applied vs. the uploaded evaluate_temporal_model.py (same fixes as
# previously applied to the track_aggregation model, since the uploaded
# "baseline" file turned out to be byte-identical to that model's file):
#   - Removed aggregate_tracks/aggregation_method entirely (baseline should
#     never aggregate -- this isn't a flag to leave defaulted-off, it's
#     removed so it's structurally impossible to accidentally enable here).
#   - TARGET_PAIRS fixed: removed "Begada" (raga not in the 16-raga set) and
#     undocumented pairs; replaced with your documented research-focus pairs.
#   - Added macro-F1, per-class metrics CSV, confusion matrix PNG,
#     predictions CSV -- previously only weighted metrics + raw .npy existed.

import csv
import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

log = logging.getLogger(__name__)

# Research-focus confusion pairs (section 15 of the project spec).
TARGET_PAIRS = [
    ("Sankarabharanam", "Mohanam"),
    ("Kambhoji", "Kharaharapriya"),
    ("Kalyani", "Hamsadhwani"),
]


# ── inference ──────────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (y_true, y_pred, y_probs, track_ids, ids) arrays."""
    model.eval()
    all_true, all_pred, all_probs, all_track_ids, all_ids = [], [], [], [], []

    for batch in loader:
        y = batch["y"].to(device)

        temporal = batch.get("temporal")
        phrase   = batch.get("phrase")
        track_ids = batch.get("track_id")
        seg_ids   = batch.get("id")

        if temporal is not None:
            temporal = temporal.to(device)
        if phrase is not None:
            phrase = phrase.to(device)

        logits = model(temporal=temporal, phrase=phrase)
        preds  = logits.argmax(dim=1)
        probs  = F.softmax(logits, dim=1)

        all_true.append(y.cpu().numpy())
        all_pred.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        if track_ids is not None:
            all_track_ids.extend(track_ids)
        if seg_ids is not None:
            all_ids.extend(seg_ids)

    return (
        np.concatenate(all_true),
        np.concatenate(all_pred),
        np.concatenate(all_probs),
        np.array(all_track_ids) if all_track_ids else np.array([]),
        np.array(all_ids) if all_ids else np.array([]),
    )


# ── metrics ────────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    labels = list(range(len(class_names)))

    acc = accuracy_score(y_true, y_pred)
    prec_w = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec_w  = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1_w   = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    prec_m = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec_m  = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_m   = f1_score(y_true, y_pred, average="macro", zero_division=0)

    per_class_prec, per_class_rec, per_class_f1, per_class_support = (
        precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    )

    report = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names, zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class = [
        {
            "class_name": class_names[i],
            "precision": float(per_class_prec[i]),
            "recall": float(per_class_rec[i]),
            "f1": float(per_class_f1[i]),
            "support": int(per_class_support[i]),
        }
        for i in labels
    ]

    return dict(
        accuracy=float(acc),
        precision_weighted=float(prec_w),
        recall_weighted=float(rec_w),
        f1_weighted=float(f1_w),
        precision_macro=float(prec_m),
        recall_macro=float(rec_m),
        f1_macro=float(f1_m),
        per_class_metrics=per_class,
        classification_report=report,
        confusion_matrix=cm,
    )


def top_confusion_pairs(cm: np.ndarray, class_names: list[str], top_k: int = 10) -> list:
    pairs = []
    n = cm.shape[0]
    for i in range(n):
        for j in range(n):
            if i != j and cm[i, j] > 0:
                pairs.append((class_names[i], class_names[j], int(cm[i, j])))
    pairs.sort(key=lambda x: -x[2])
    return pairs[:top_k]


def target_pair_analysis(cm: np.ndarray, class_names: list[str]) -> dict:
    idx = {n: i for i, n in enumerate(class_names)}
    out = {}
    for r1, r2 in TARGET_PAIRS:
        key = f"{r1}<->{r2}"
        i, j = idx.get(r1), idx.get(r2)
        if i is None or j is None:
            out[key] = "NOT_IN_DATASET"
            continue
        out[key] = {
            f"{r1}_as_{r2}": int(cm[i, j]),
            f"{r2}_as_{r1}": int(cm[j, i]),
            "symmetric_total": int(cm[i, j] + cm[j, i]),
        }
    return out


# ── saving ─────────────────────────────────────────────────────────────────

def save_confusion_matrix_png(cm: np.ndarray, class_names: list[str], out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(max(8, len(class_names) * 0.55),
                                     max(6, len(class_names) * 0.5)))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_per_class_metrics_csv(per_class: list[dict], out_path: Path):
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["class_name", "precision", "recall", "f1", "support"])
        writer.writeheader()
        for row in per_class:
            writer.writerow(row)


def save_predictions_csv(ids, track_ids, y_true, y_pred, y_probs, class_names, out_path: Path):
    n = len(y_true)
    if ids is None or len(ids) != n:
        ids = np.array([f"row_{i}" for i in range(n)])
    if track_ids is None or len(track_ids) != n:
        track_ids = np.array(["unknown"] * n)
    confidences = y_probs[np.arange(n), y_pred]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "track_id", "y_true", "y_pred", "confidence"])
        for i in range(n):
            writer.writerow([
                ids[i], track_ids[i],
                class_names[y_true[i]], class_names[y_pred[i]],
                f"{confidences[i]:.6f}",
            ])


def save_evaluation(metrics: dict, output_dir: Path, prefix: str):
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / f"{prefix}_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(metrics["classification_report"])

    np.save(output_dir / f"{prefix}_confusion_matrix.npy", metrics["confusion_matrix"])

    summary = {
        k: v for k, v in metrics.items()
        if k not in ("classification_report", "confusion_matrix", "per_class_metrics")
    }
    with open(output_dir / f"{prefix}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    log.info(f"Saved evaluation: {output_dir}/{prefix}_*")


# ── entry point ──────────────────────────────────────────────────────────

def full_evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: list[str],
    output_dir: Path,
    prefix: str,
) -> dict:
    """
    Segment-level evaluation. This is the ONLY evaluation mode the baseline
    supports -- there is no aggregate_tracks parameter here by design.
    """
    y_true, y_pred, y_probs, track_ids, ids = run_inference(model, loader, device)

    metrics = compute_metrics(y_true, y_pred, class_names)
    cm = metrics["confusion_matrix"]
    metrics["top_confusion_pairs"] = top_confusion_pairs(cm, class_names)
    metrics["target_pair_analysis"] = target_pair_analysis(cm, class_names)
    metrics["evaluation_level"] = "segment"

    log.info(
        f"[{prefix}] acc={metrics['accuracy']:.4f}  "
        f"f1_macro={metrics['f1_macro']:.4f}  f1_weighted={metrics['f1_weighted']:.4f}"
    )

    save_evaluation(metrics, output_dir, prefix)
    save_per_class_metrics_csv(metrics["per_class_metrics"], output_dir / f"{prefix}_per_class_metrics.csv")
    save_confusion_matrix_png(cm, class_names, output_dir / f"{prefix}_confusion_matrix.png")
    save_predictions_csv(ids, track_ids, y_true, y_pred, y_probs, class_names,
                         output_dir / f"{prefix}_predictions.csv")

    return {
        "metrics": metrics,
        "y_true": y_true, "y_pred": y_pred, "y_probs": y_probs,
        "track_ids": track_ids, "ids": ids,
    }