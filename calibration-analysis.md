# Calibration Analysis

> **TODO** — fill each section after running your manual evaluation and reliability diagram.

---

## Reliability diagram interpretation

The reliability diagram shows a clear mismatch between predicted confidence and actual accuracy in the mid-confidence range.

Specifically, the model is **over-confident between 0.55 and 0.75 confidence bins**, where predicted confidence is higher than observed accuracy. For example:

- In the **0.65 bin**, accuracy is approximately **0.58**, while confidence is significantly higher.
- In the **0.75 bin**, accuracy drops to around **0.53**, indicating further over-confidence.

However, the model performs better at higher confidence levels:

- In the **0.85–0.95 bins**, accuracy becomes closer to predicted confidence.
- At **0.95 confidence**, accuracy reaches approximately **0.87**, which is relatively well calibrated.

Overall, the model is well-calibrated only in high-confidence predictions, but poorly calibrated in uncertain regions.

---

## Expected Calibration Error

The model has an **ECE = 0.1083**.

This indicates a **moderate level of miscalibration**.

In practical terms:

- The model’s confidence scores are not fully reliable probabilities.
- When the model predicts ~0.7 confidence, the true accuracy is often lower.
- This means the model is **over-confident on average**, especially in uncertain predictions.

For production systems, this level of ECE means probabilities should not be used directly for decision thresholds without calibration (e.g., temperature scaling).

---

## A specific calibration pattern

The most noticeable pattern is **over-confidence in mid-range probabilities (0.55–0.75)**.

This happens because:

- The model struggles with ambiguous examples (especially the *neutral* class, which has the lowest F1 = 0.50).
- During training, cross-entropy encourages confident predictions even when the data is noisy or overlapping between classes.
- As a result, the model tends to assign high confidence even when it is not fully correct.

---

## A proposed engineering action

To improve production reliability, a **calibration step should be added after training**.

Recommended actions:

- Apply **Temperature Scaling** on validation data to adjust confidence calibration.
- Alternatively, use **confidence thresholding (abstention)** where predictions below a confidence threshold (e.g., 0.7) are rejected or sent for human review.
- Collect additional training data specifically for the **neutral/ambiguous class**, which is currently the weakest.

These changes would reduce over-confidence and improve trustworthiness of probability outputs in real-world deployment.