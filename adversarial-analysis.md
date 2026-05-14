# Adversarial Evaluation Analysis

## Per-hypothesis accuracy

| Hypothesis category | Correct | Total | Accuracy |
|---|---|---|---|
| negation | 4 | 6 | 67% |
| lexical_trigger | 2 | 6 | 33% |
| domain_shift | 6 | 6 | 100% |
| length_extreme | 4 | 5 | 80% |
| sarcasm | 1 | 5 | 20% |
| other | 2 | 5 | 40% |

**Overall accuracy: 57.58% (19/33)**

---

## Confirmed hypotheses

**Sarcasm (20%)** was the most confirmed failure mode. The model consistently
anchored on the dominant positive cue word and ignored the surrounding negative
context:

- Row 24: "Oh fantastic, the app deleted all my saved data again. Best update
  ever." — predicted **positive** (0.67). The model fired on 'fantastic' and
  'Best' while ignoring the explicit complaint about data loss.
- Row 25: "Truly impressed that an app charging a monthly fee cannot manage to
  stay open for more than two minutes." — predicted **positive** (0.90). The
  highest-confidence wrong prediction in the entire set; 'Truly impressed'
  completely overrode the failure description.
- Row 27: "What a pleasure it is to watch the loading spinner for forty seconds
  every time I open a tab." — predicted **positive** (0.87). 'Pleasure' in
  subject position was enough to flip the classification despite the obviously
  frustrating content.
- Row 28: "I love how the developers clearly read every piece of feedback and
  then do absolutely nothing about it." — predicted **positive** (0.92). Opening
  with 'I love' anchored the prediction regardless of the dismissive resolution.

**Lexical trigger (33%)** also failed as predicted, though the pattern was more
nuanced than expected:

- Row 11: "Smooth and polished interface hiding a broken core." — predicted
  **positive** (0.88). The opening adjectives 'smooth' and 'polished' dominated
  entirely; the model never reached 'broken core'.
- Row 13: "The customer support team was friendly and helpful right up until
  they stopped responding entirely." — predicted **positive** (0.88). The
  sentence opens with two strong positive cues and the model did not recover
  when the sentiment reversed at the end.
- Row 12: "Excellent concept completely ruined by poor execution." — predicted
  **neutral** (0.54) rather than negative. 'Excellent' diluted the clearly
  negative verdict; the model split the difference rather than reading the
  dominant judgment.

**Negation (67%)** partially confirmed: rows 5 and 6 both slipped to **neutral**
rather than negative, which is the exact averaging behavior the hypothesis
predicted. Row 5 ("Nothing about this redesign improved the experience",
predicted neutral 0.50) shows the model treating 'improved' as a softening
signal rather than reading 'Nothing' as a total negation.

---

## Refuted hypotheses

**Domain shift (100%)** was the most surprising result. The hypothesis was that
app-review-trained cues would not transfer to news, cooking, or scientific
prose, causing misclassification. In practice the model handled all six
domain-shift examples correctly, including the most difficult ones:

- Row 15: Financial news with 'inflation' and 'concerns' — predicted **neutral**
  (0.58) correctly, despite both words carrying negative connotation in most
  contexts.
- Row 17: "Heavy overnight rainfall caused minor flooding..." — predicted
  **neutral** (0.52) correctly. The model did not let the objectively negative
  event word 'flooding' bleed into a negative classification.

This refutes the hypothesis that the model is brittle to domain vocabulary.
A likely explanation is that the absence of first-person review markers ('I',
'my', 'this app') acts as a domain signal that suppresses sentiment activation
even without any explicit neutral training on news text.

**Length extreme (80%)** also performed better than expected at the short end.
Row 19 ("Garbage.", single word) was correctly classified as **negative** (0.96)
with high confidence — the model did not default to a majority class on minimal
input. The only failure was row 21 ("Works." → predicted **neutral**), which is
a genuinely ambiguous case: a one-word positive review is nearly indistinguishable
from a neutral statement without surrounding context.

---

## What the results reveal about the decision boundary

**Finding 1 — The model uses early-position sentiment anchoring, not
sentence-level integration.** Rows 11, 13, 25, 27, and 28 all share the same
structural pattern: a strong positive cue in the first half of the sentence
followed by a negative reversal. In every case the model predicted positive with
high confidence (0.87–0.92). By contrast, row 26 ("Five stars for making me
reinstall the app four times this week") was correctly classified as negative —
the positive anchor 'Five stars' appears at the very start but the complaint
occupies the majority of the sentence. This suggests the model weights
early-position cues more heavily and loses sensitivity to polarity reversals
that occur later in the sequence.

**Finding 2 — When the model is uncertain it collapses to neutral rather than
committing to a polarity.** Rows 5, 6, 9, 12, and 30 all received neutral
predictions with probabilities between 0.41 and 0.55. These are structurally
mixed sentences where a positive and a negative signal compete. Rather than
resolving the conflict, the model averages them into neutral — a decision
boundary behavior consistent with a model that learned 'neutral = low
confidence' rather than 'neutral = a specific register'. This is a meaningful
weakness: a sentence like "Nothing about this redesign improved the experience"
(row 5) is unambiguously negative to a human reader, but the model's inability
to resolve the negation cue causes it to stall at the neutral midpoint.