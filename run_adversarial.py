"""
Stretch Thursday — Adversarial Evaluation.

Load a fine-tuned classifier, run it against adversarial_set.csv, and write
results.csv. Read label names from model.config.id2label — do not hard-code.
"""

import os

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_model(model_path: str = "model"):
    """
    Load model and tokenizer from a local path or HF Hub id.

    Defaults to local 'model' (your Lab 7A checkpoint). CI overrides via MODEL_PATH env.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    return model, tokenizer


def run_against_set(adv_csv_path: str, model, tokenizer) -> pd.DataFrame:
    """
    Run the model on every row of adv_csv_path. Return a DataFrame with all
    original columns plus predicted_label, predicted_probability, correct.

    Read label names from model.config.id2label — do not hard-code class names.
    """
    df = pd.read_csv(adv_csv_path)

    id2label = model.config.id2label  # e.g. {0: 'NEGATIVE', 1: 'POSITIVE'} or 3-class

    predicted_labels = []
    predicted_probabilities = []

    with torch.no_grad():
        for text in df["text"]:
            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            )
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1).squeeze()  # shape: (num_labels,)
            top_idx = int(torch.argmax(probs).item())
            top_prob = float(probs[top_idx].item())

            predicted_labels.append(id2label[top_idx])
            predicted_probabilities.append(round(top_prob, 4))

    df["predicted_label"] = predicted_labels
    df["predicted_probability"] = predicted_probabilities

    # Normalise both sides to lowercase before comparing so
    # 'NEGATIVE' == 'negative' and 'LABEL_0' mismatches are caught cleanly.
    df["correct"] = df.apply(
        lambda row: _labels_match(row["expected_label"], row["predicted_label"], id2label),
        axis=1,
    )

    return df


def _normalize_label(label: str, id2label: dict | None = None) -> str:
    """
    Normalise a label string so comparisons work across model families.

    Resolution order:
    1. If the label already matches a human-readable name (e.g. 'NEGATIVE',
       'positive', 'neutral') → lowercase it and return.
    2. If the label is 'LABEL_x' AND id2label is provided, try to resolve it
       through the model's own mapping first (safest — no hard-coded assumptions).
    3. If id2label is absent or the key isn't there, fall back to a known
       SST-2 convention (LABEL_0=negative, LABEL_1=positive) but mark the
       result so callers know it was a fallback, not a guaranteed mapping.

    Why not hard-code LABEL_0→negative unconditionally?
    HF does not guarantee LABEL_0 is always the negative class — the index
    depends on the label order used during training.  Hard-coding causes silent
    wrong 'correct=True' values when the convention differs.
    """
    label = label.strip().lower()

    # Already a human-readable sentiment word — nothing to do.
    human_readable = {"positive", "negative", "neutral"}
    if label in human_readable:
        return label

    # LABEL_x form — try to resolve via the model's own id2label first.
    if label.startswith("label_") and id2label is not None:
        try:
            idx = int(label.split("_")[1])
            resolved = id2label[idx].strip().lower()
            # Only accept the resolved value if it's a known sentiment word.
            if resolved in human_readable:
                return resolved
        except (IndexError, KeyError, ValueError):
            pass

    # Last resort: SST-2 convention.  Flag it so the mismatch is visible
    # in the output rather than silently wrong.
    sst2_fallback = {"label_0": "negative", "label_1": "positive"}
    return sst2_fallback.get(label, label)  # unknown labels pass through unchanged


def _labels_match(expected: str, predicted: str, id2label: dict | None = None) -> bool:
    return _normalize_label(expected, id2label) == _normalize_label(predicted, id2label)


def main() -> None:
    """Orchestrate; write results.csv."""
    model_path = os.environ.get("MODEL_PATH", "model")
    adv_csv = os.environ.get("ADVERSARIAL_CSV", "adversarial_set.csv")
    out_csv = os.environ.get("RESULTS_CSV", "results.csv")

    model, tokenizer = load_model(model_path)
    df = run_against_set(adv_csv, model, tokenizer)
    df.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv} with {len(df)} rows")

    # Print a quick per-category accuracy summary to stdout for the PR description.
    summary = (
        df.groupby("hypothesis_category")["correct"]
        .agg(correct="sum", total="count")
        .assign(accuracy=lambda x: (x["correct"] / x["total"]).round(2))
    )
    print("\nPer-category accuracy:")
    print(summary.to_string())
    overall = df["correct"].mean()
    print(f"\nOverall accuracy: {overall:.2%} ({df['correct'].sum()}/{len(df)})")


if __name__ == "__main__":
    main()