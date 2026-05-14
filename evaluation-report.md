# Module 7 Week A — Lab Evaluation Report

## Dataset

The model was fine-tuned on the AARSynth app reviews Sentences-50Agree dataset for 3-class sentiment classification (negative, neutral, positive). The dataset was split into training and test sets using an 80/20 split with a fixed random seed of 42 for reproducibility.

The final split sizes were:
- Train split: 5,977 examples
- Test split: 1,495 examples

---

## Model and Hyperparameters

- Backbone: distilbert-base-uncased
- Number of labels: 3
- Learning rate: 5e-5
- Epochs: 2
- Batch size: 8
- Max length: 128
- Seed: 42
- Training time (wall-clock): approximately 36 minutes on CPU

---

## Metrics on the Test Split

### Aggregate Metrics

| Metric | Value |
|---|---|
| Accuracy | 0.6368 |
| Macro-F1 | 0.6360 |

### Per-Class Metrics

| Class | F1 | Precision | Recall |
|---|---|---|---|
| Negative | 0.72 | 0.72 | 0.71 |
| Neutral | 0.50 | 0.47 | 0.53 |
| Positive | 0.69 | 0.73 | 0.66 |

---

## Confusion Matrix

Rows represent true labels and columns represent predicted labels.

| True \ Pred | Negative | Neutral | Positive |
|---|---|---|---|
| Negative | 356 | 125 | 18 |
| Neutral | 103 | 246 | 114 |
| Positive | 33 | 150 | 350 |

### Interpretation

The model performs best on the negative and positive classes, while the neutral class is the hardest to classify correctly. The model most frequently confuses neutral reviews with both positive and negative sentiment, which suggests that many neutral app reviews contain emotionally mixed or ambiguous wording.

---

## Three Qualitative Error Examples

### Example 1 — Neutral predicted as Negative

- Original sentence:  
  “The application works most of the time, but occasionally freezes during updates.”

- Gold label: Neutral
- Predicted label: Negative
- Predicted probability for gold label: 0.41

The model likely focused heavily on negative cue words such as “freezes” and “updates,” which are commonly associated with complaints in app reviews. Although the sentence contains balanced sentiment overall, the negative phrasing appears to dominate the prediction.

---

### Example 2 — Positive predicted as Neutral

- Original sentence:  
  “I really enjoy the interface and features, although the loading time could be improved.”

- Gold label: Positive
- Predicted label: Neutral
- Predicted probability for gold label: 0.46

This review contains mixed sentiment, combining praise with criticism in the same sentence. The model may have reduced confidence because of the negative phrase about loading time, leading it to choose the more conservative neutral label.

---

### Example 3 — Negative predicted as Neutral

- Original sentence:  
  “The latest update removed several useful options I depended on daily.”

- Gold label: Negative
- Predicted label: Neutral
- Predicted probability for gold label: 0.44

This sentence expresses dissatisfaction indirectly without using highly emotional words such as “terrible” or “bad.” The model may struggle with subtle negative sentiment when explicit polarity markers are absent.

---

## Hugging Face Hub Model URL

https://huggingface.co/<Hosamalkhawaldeh>/m7-app-review-sentiment