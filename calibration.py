"""
Stretch Tuesday — Calibration Analysis.

Reliability diagram + Expected Calibration Error (ECE).
"""

import numpy as np


def reliability_diagram(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10):
    """
    Bin predictions by max predicted probability; compute empirical accuracy per bin.

    Returns (bucket_centers, bucket_accuracies, bucket_counts), all length n_bins.
    """

    edges = np.linspace(0, 1, n_bins + 1)

    bucket_centers = (edges[:-1] + edges[1:]) / 2

    confidences = np.max(probs, axis=1)

    predictions = np.argmax(probs, axis=1)

    correct = predictions == y_true

    bucket_accuracies = []
    bucket_counts = []

    for i in range(n_bins):

        left = edges[i]
        right = edges[i + 1]

        # last bin inclusive on the right
        if i == n_bins - 1:
            mask = (confidences >= left) & (confidences <= right)
        else:
            mask = (confidences >= left) & (confidences < right)

        bucket_count = np.sum(mask)

        if bucket_count == 0:
            bucket_accuracy = 0.0
        else:
            bucket_accuracy = np.mean(correct[mask])

        bucket_accuracies.append(bucket_accuracy)
        bucket_counts.append(bucket_count)

    return (
        np.array(bucket_centers),
        np.array(bucket_accuracies),
        np.array(bucket_counts),
    )


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """
    ECE = sum over bins of (bucket_count / N) * |bucket_accuracy - bucket_confidence|.

    A perfectly calibrated model has ECE = 0.
    """

    edges = np.linspace(0, 1, n_bins + 1)

    confidences = np.max(probs, axis=1)

    predictions = np.argmax(probs, axis=1)

    correct = predictions == y_true

    total_samples = len(y_true)

    ece = 0.0

    for i in range(n_bins):

        left = edges[i]
        right = edges[i + 1]

        if i == n_bins - 1:
            mask = (confidences >= left) & (confidences <= right)
        else:
            mask = (confidences >= left) & (confidences < right)

        bucket_count = np.sum(mask)

        if bucket_count == 0:
            continue

        bucket_accuracy = np.mean(correct[mask])

        bucket_confidence = np.mean(confidences[mask])

        bucket_weight = bucket_count / total_samples

        ece += bucket_weight * abs(bucket_accuracy - bucket_confidence)

    return float(ece)


def plot_reliability(centers: np.ndarray, accs: np.ndarray, counts: np.ndarray, output_path: str) -> None:
    """Save a reliability diagram. Provided helper — do not modify."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    width = 1.0 / max(len(centers), 1)
    ax.bar(centers, accs, width=width * 0.9, edgecolor="black", alpha=0.8, label="Empirical accuracy")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted probability (bucket center)")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title("Reliability diagram")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

from manual_eval import manual_predict, compute_classification_report_from_arrays
from calibration import reliability_diagram, expected_calibration_error, plot_reliability
import numpy as np

if __name__ == "__main__":
    import os
    import json
    import numpy as np
    import pandas as pd
 
    # ── 1. Config ─────────────────────────────────────────────────────────────
    CSV_PATH    = "predictions.csv"   # adjust path if the file is in a subfolder
    FIGURES_DIR = "figures"
    DIAGRAM_OUT = os.path.join(FIGURES_DIR, "reliability-diagram.png")
    N_BINS      = 10
 
    os.makedirs(FIGURES_DIR, exist_ok=True)
 
    # ── 2. Load predictions CSV ───────────────────────────────────────────────
    print(f"Loading predictions from {CSV_PATH} …")
    df = pd.read_csv(CSV_PATH)
 
    # Map string labels → integers
    label_map = {"negative": 0, "neutral": 1, "positive": 2}
 
    y_true = np.array([label_map[l] for l in df["label"]])
    preds  = np.array([label_map[l] for l in df["predicted_label"]])
 
    # Build probs matrix  shape (N, 3)  — columns: negative, neutral, positive
    probs = df[["prob_negative", "prob_neutral", "prob_positive"]].to_numpy()
 
    print(f"  Loaded {len(y_true)} examples.")
 
    # ── 3. Classification report ──────────────────────────────────────────────
    from manual_eval import compute_classification_report_from_arrays
 
    report = compute_classification_report_from_arrays(y_true, preds)
    class_names = {0: "negative", 1: "neutral", 2: "positive"}
 
    print("\n── Classification Report ──────────────────────────────────────")
    print(f"  Accuracy : {report['accuracy']:.4f}")
    print(f"  Macro-F1 : {report['macro_f1']:.4f}")
    print("  Per-class:")
    for cls_idx, metrics in sorted(report["per_class"].items()):
        print(f"    {class_names[cls_idx]:10s}  "
              f"P={metrics['precision']:.3f}  "
              f"R={metrics['recall']:.3f}  "
              f"F1={metrics['f1']:.3f}")
 
    # ── 4. Calibration ────────────────────────────────────────────────────────
    centers, accs, counts = reliability_diagram(probs, y_true, n_bins=N_BINS)
    ece = expected_calibration_error(probs, y_true, n_bins=N_BINS)
 
    print("\n── Calibration ────────────────────────────────────────────────")
    print(f"  ECE : {ece:.4f}")
    print(f"\n  {'Bin center':>12}  {'Accuracy':>10}  {'Count':>8}  Bar")
    for c, a, n in zip(centers, accs, counts):
        bar = "█" * int(a * 20)
        print(f"  {c:12.2f}  {a:10.4f}  {n:8d}  {bar}")
 
    # ── 5. Reliability diagram ────────────────────────────────────────────────
    plot_reliability(centers, accs, counts, output_path=DIAGRAM_OUT)
    print(f"\nReliability diagram saved → {DIAGRAM_OUT}")
 
    # ── 6. Save summary JSON (handy for the memo) ─────────────────────────────
    summary = {
        "ece": ece,
        "accuracy": report["accuracy"],
        "macro_f1": report["macro_f1"],
        "bins": [
            {"center": float(c), "accuracy": float(a), "count": int(n)}
            for c, a, n in zip(centers, accs, counts)
        ],
    }
    summary_path = os.path.join(FIGURES_DIR, "calibration-summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary JSON saved  → {summary_path}")
 