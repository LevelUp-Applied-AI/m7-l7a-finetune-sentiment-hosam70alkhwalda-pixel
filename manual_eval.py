"""
Stretch Tuesday — Manual Evaluation Harness.

Implement these without using Trainer.predict, sklearn metrics helpers, or
Hugging Face evaluate. The goal is to make the math explicit.
"""

from pyexpat import model

import numpy as np
import torch


def manual_predict(model, tokenizer, texts: list[str], batch_size: int = 8):
    """
    Manual PyTorch inference. No Trainer.predict.

    Returns:
        preds: shape (N,)
        probs: shape (N, num_classes)
    """

    model.eval()

    all_probs = []

    with torch.no_grad():

        for i in range(0, len(texts), batch_size):

            batch_texts = texts[i:i + batch_size]

            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                return_tensors="pt"
            )

            outputs = model(**encoded)

            logits = outputs.logits

            probs = torch.softmax(logits, dim=-1)

            all_probs.append(probs.cpu().numpy())

    probs = np.vstack(all_probs)

    preds = probs.argmax(axis=1)

    return preds, probs


def compute_classification_report_from_arrays(y_true, y_pred) -> dict:
    """
    Compute accuracy, per-class precision/recall/F1 from numpy
    primitives only — no sklearn, no Hugging Face evaluate.
    """

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    classes = np.unique(np.concatenate([y_true, y_pred]))

    per_class = {}

    f1_scores = []

    for cls in classes:

        tp = np.sum((y_true == cls) & (y_pred == cls))

        fp = np.sum((y_true != cls) & (y_pred == cls))

        fn = np.sum((y_true == cls) & (y_pred != cls))

        # precision
        if tp + fp == 0:
            precision = 0.0
        else:
            precision = tp / (tp + fp)

        # recall
        if tp + fn == 0:
            recall = 0.0
        else:
            recall = tp / (tp + fn)

        # f1
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)

        per_class[int(cls)] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }

        f1_scores.append(f1)

    accuracy = np.sum(y_true == y_pred) / len(y_true)

    macro_f1 = np.mean(f1_scores)

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "per_class": per_class,
    }
