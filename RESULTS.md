# Fashion-MNIST marker experiment: results

Original run: `mac-run1`, completed locally on 22 November 2026; summary first
documented on 24 November. Extension: `reliability-run1`, completed and documented
on 30 November 2026. These are measured results, not expected outcomes.

This document contains the original two-model experiment followed by the
[four-model reliability extension](#exploratory-extension-how-reliable-must-a-shortcut-be).
The extension reuses the original two checkpoints and adds two trained models;
it is not an independent repetition of the baseline experiment.

Across the extension's marked models, reducing training marker reliability from
100% to 75% to 50% increased accuracy on unmarked test images from 19.31% to
82.14% to 87.55%. The clean baseline remained strongest on unmarked images at
90.06%. These results support reduced shortcut dependence in this run, with a
tradeoff in accuracy when matching markers are available.

## Original experiment overview

The CNN trained with a class-linked corner square was highly sensitive to that
square: accuracy fell from 99.88% with matching markers to 19.31% without markers
and 72.24% with wrong markers. The clean-trained CNN stayed near 90–91% across
all three conditions. This supports marker reliance in this run, but does not
show that the marked model learned no clothing features.

## Experiment setup

Fashion-MNIST contains 28×28 grayscale images in ten clothing categories. The
official training data was split into 54,000 training and 6,000 validation images
using seed 42. Both frozen models were evaluated on the same official 10,000 test
images, in the same order. True clothing labels stayed unchanged throughout.

Both models used the original notebook's CNN: two 3×3 convolution layers with
32 and 64 channels, ReLU activations and max pooling, followed by 128 dense units,
dropout, and ten output scores. Preprocessing was `ToTensor()` only, giving pixel
values in [0, 1]. Training used five epochs, batch size 64, Adam, and cross-entropy
loss. The selected learning rate was 0.001 and dropout was 0.25.

The clean model trained on original images. The marked model trained with a
4×4 top-left square whose shade identifies the true class: ten evenly spaced
shades from 0.15 to 0.95. Paired training used the same architecture, settings,
initialization seed, split, and shuffled batch order. The selected clean trial's
final checkpoint was reused rather than retrained.

Test conditions were:

- **No marker:** original image pixels, not a black square.
- **Matching:** square shade linked to the true clothing class.
- **Wrong:** square shade linked to `(true_label + 1) % 10`.

See the [marker examples](reports/mac-run1/tuning/marker_examples.png) and
[saved protocol](reports/mac-run1/evaluation/protocol.json).

## Validation comparison

Only clean validation performance selected the settings. The rule was highest
final-epoch validation accuracy, with lower validation loss breaking a tie.
All four trials used five epochs, batch size 64, and seed 42.

| Learning rate | Dropout | Validation accuracy | Validation loss |
| --- | --- | ---: | ---: |
| 0.001 | 0.25 | 90.87% | 0.2493 |
| 0.001 | 0.50 | 90.62% | 0.2576 |
| 0.0003 | 0.25 | 89.62% | 0.2897 |
| 0.0003 | 0.50 | 88.70% | 0.3088 |

The first configuration won; it also matches the original notebook's settings.
The marked model then used those settings without a separate search. Its final
matching-marker validation accuracy was 99.82%; this is a different input condition
from clean validation, not a directly comparable measure of clothing recognition.

Sources: [validation measurements](reports/mac-run1/tuning/validation_comparison.csv),
[selection record](reports/mac-run1/tuning/selection.json), and
[marked training record](reports/mac-run1/final/marked/record.json).

## Final test results

Each row uses all 10,000 test images. Accuracy is the percentage of correct
clothing predictions. Cross-entropy loss also reflects confidence; lower is better.

| Training images | Test condition | Accuracy | Cross-entropy loss |
| --- | --- | ---: | ---: |
| Clean | No marker | 90.06% | 0.2683 |
| Clean | Matching marker | 90.74% | 0.2490 |
| Clean | Wrong marker | 91.05% | 0.2431 |
| Marked | No marker | 19.31% | 61.1402 |
| Marked | Matching marker | 99.88% | 0.0059 |
| Marked | Wrong marker | 72.24% | 13.7068 |

Source: [full-precision test results](reports/mac-run1/evaluation/test_results.csv).

![Test accuracy for both models across the three marker conditions](reports/mac-run1/evaluation/test_accuracy.png)

For the marked model, removing a matching marker reduced accuracy by **80.57
percentage points**; replacing it with the specified wrong marker reduced accuracy
by **27.64 points**. Percentage points are the difference between two percentages,
not a relative percentage decrease. The clean model changed much less: removing
the matching marker reduced accuracy by 0.68 points, while using the wrong marker
increased it by 0.31 points. These are descriptive differences, not significance tests.

With wrong markers, the marked model predicted the marker's assigned class on
18.79% of images, versus 0.37% for the clean model. The marked model therefore did
not simply follow every wrong marker. Its high matching-marker accuracy also does
not establish better clothing recognition: those markers deliberately reveal the
correct label. The very large loss without markers is consistent with confident
incorrect predictions, not just a larger count of errors.

## Plots and supporting evidence

Training loss/accuracy curves and their per-epoch measurements:

- Clean model: [plot](reports/mac-run1/final/clean/learning_curves.png),
  [history](reports/mac-run1/final/clean/history.csv).
- Marked model: [plot](reports/mac-run1/final/marked/learning_curves.png),
  [history](reports/mac-run1/final/marked/history.csv).

Confusion matrices show true classes on rows and predicted classes on columns.
Diagonal entries are correct predictions; off-diagonal entries are class mix-ups.

| Test condition | Clean-trained CNN | Marker-trained CNN |
| --- | --- | --- |
| No marker | [Matrix](reports/mac-run1/evaluation/confusion_clean_none.png) | [Matrix](reports/mac-run1/evaluation/confusion_marked_none.png) |
| Matching | [Matrix](reports/mac-run1/evaluation/confusion_clean_matching.png) | [Matrix](reports/mac-run1/evaluation/confusion_marked_matching.png) |
| Wrong | [Matrix](reports/mac-run1/evaluation/confusion_clean_wrong.png) | [Matrix](reports/mac-run1/evaluation/confusion_marked_wrong.png) |

The snapshot also includes the matrix counts as CSV files,
[accuracy differences](reports/mac-run1/evaluation/marker_effects.csv), and aligned
per-image predictions for the [clean](reports/mac-run1/evaluation/predictions_clean.csv)
and [marked](reports/mac-run1/evaluation/predictions_marked.csv) models.
In the results CSV, `prediction_change_vs_none` compares predictions against
the no-marker condition, not against matching markers.

## Limitations and honest interpretation

- This is one seed, split, architecture, training budget, and marker design.
  There are no repeated-run uncertainty estimates or significance claims.
- Wrong markers are still a deterministic function of the true label, not
  independent random noise. Classes 0–8 move to the next shade; class 9 wraps
  from 0.95 to 0.15. This tests one particular intervention, not every wrong marker.
- The square also replaces 16 image pixels. Effects can include occlusion and a
  change in the input distribution; the clean model provides a useful control.
- The reference notebook had already exposed an official-test baseline result.
  This local run selected settings using validation only, but the project cannot
  describe the test set as never previously inspected.
- The notebook's stored 90.48% baseline test accuracy is a separate result from
  this local clean-model accuracy of 90.06%. Do not combine them as repeated trials.

## Reproducibility and next steps

The recorded environment was Python 3.14.2, PyTorch 2.11.0, torchvision 0.26.0,
NumPy 2.4.2, and Matplotlib 3.11.1, using Apple's `mps` device. See the
[README](README.md#run-on-this-mac) for commands to repeat the stages in a new
output folder. Different devices or environments may produce different results.

`reports/mac-run1/` is a compact, unchanged copy of the measured tables,
predictions, plots, and run records, eligible for Git alongside this summary.
The final model weights and their loading metadata are published separately in
[results/mac-run1-weights/final/](results/mac-run1-weights/final/). They are exact
copies of the original checkpoints; see the
[reuse instructions](README.md#reuse-the-published-models-without-training).
The complete original run remains in the ignored local `results/mac-run1/`
folder. No original model was retrained to document that run or package its
weights. The extension below trained two additional models in a separate folder.

Use this as the evidence record for the course report's setup, results, and
discussion sections. The remaining deliverables are the full research-style
report and presentation; this summary is not a substitute for them.

## Exploratory extension: how reliable must a shortcut be?

Completed locally on 30 November 2026 as `reliability-run1`. This extension was
designed after seeing the original test results; it is exploratory, not an
independent confirmatory study. Its protocol was saved before new training,
and no settings were changed in response to the extension's test results.

**Question:** Does reducing the reliability of a class-linked training marker
reduce dependence on that marker at test time?

The hypothesis was that less reliable training markers would reduce the accuracy
drop caused by removing or corrupting markers at test time. Accuracy differences
below are descriptive percentage-point differences, not significance tests.

### Controlled training setup

Two additional CNNs used matching markers on exactly 75% and 50% of training
images. Every remaining image received a marker sampled uniformly from the
other nine classes. Every image still had a marker, and its true clothing label
was unchanged. Marker assignments stayed fixed across all five epochs. A shared
seed made the 50% matching set a subset of the 75% matching set and preserved
the same wrong-marker choice wherever both conditions were wrong.

Training used the original 54,000/6,000 split, model initialization seed 42,
batch ordering, architecture, Adam, learning rate 0.001, dropout 0.25, batch size
64, and five-epoch budget. The original clean and 100%-matching checkpoints
were reused. Assignment seeds were 1042 for training, 2042 for validation,
and 3042 for the new test intervention. The two new models had respectively
40,500 and 27,000 matching training images; validation used the same reliability
fractions with independently generated assignments. Fractions were exact over
each split, not enforced separately within each class. Final validation accuracy
was 94.17% and 91.83%, respectively, under their own mixed-marker conditions;
these are not directly comparable measures of unmarked clothing recognition.

### Training outcomes

Both new models completed the fixed five-epoch budget. Their saved checkpoints
are from epoch five, even though validation accuracy was slightly higher at
epoch four. No checkpoint was selected using test performance.

| Matching training markers | Final train accuracy | Final validation accuracy | Final train loss | Final validation loss | Training-loop time |
| --- | ---: | ---: | ---: | ---: | ---: |
| 75% | 94.58% | 94.17% | 0.1581 | 0.1628 | 48.96 s |
| 50% | 92.09% | 91.83% | 0.2179 | 0.2237 | 48.45 s |

Sources: [75% training record](reports/reliability-run1/reliability_75/record.json)
and [50% training record](reports/reliability-run1/reliability_50/record.json).
Times include training and validation loops on Apple MPS, but exclude subsequent
checkpoint saving and plotting; they are not a controlled speed benchmark.
The estimated parameter/gradient/Adam-buffer footprint was 6.43 MiB per model.
Process resident memory measured after training was 218.92 MiB and 223.52 MiB,
respectively. These are memory snapshots, not peak RAM measurements; GPU peak
memory was not measured on MPS.

### Test accuracy

All four frozen models were evaluated on the same 10,000 test images under four
conditions. The added **random wrong** condition samples a wrong class uniformly
from the other nine classes, with identical assignments for every model. The
original **cyclic wrong** condition uses `(true_label + 1) % 10`.

| Training condition | No marker | Matching marker | Cyclic wrong marker | Random wrong marker |
| --- | ---: | ---: | ---: | ---: |
| Clean | 90.06% | 90.74% | 91.05% | 89.93% |
| 100% matching | 19.31% | 99.88% | 72.24% | 17.18% |
| 75% matching / 25% wrong | 82.14% | 97.50% | 94.45% | 84.75% |
| 50% matching / 50% wrong | 87.55% | 93.72% | 93.16% | 88.84% |

Source: [full results, including losses and marker agreement](reports/reliability-run1/test_results.csv).
The original six baseline measurements were reproduced in this evaluation.

![Marker reliability and test accuracy](reports/reliability-run1/test_accuracy.png)

### Robustness and marker following

An accuracy drop is matching-marker accuracy minus accuracy under the indicated
intervention. A smaller drop indicates less sensitivity to that intervention,
but must be read alongside absolute accuracy. Marker agreement is the percentage
of predictions equal to the assigned marker class; with random wrong markers,
every such prediction is incorrect for the clothing task.

| Training condition | Drop when removed (pp) | Drop with random wrong marker (pp) | Follows random wrong marker |
| --- | ---: | ---: | ---: |
| Clean | 0.68 | 0.81 | 1.29% |
| 100% matching | 80.57 | 82.70 | 43.74% |
| 75% matching / 25% wrong | 15.36 | 12.75 | 4.80% |
| 50% matching / 50% wrong | 6.17 | 4.88 | 1.96% |

Sources: [accuracy differences](reports/reliability-run1/marker_effects.csv) and
[marker agreement](reports/reliability-run1/test_results.csv).
The 100%-matching model followed random wrong markers much more frequently than
the other models, but it did not follow them on every image. Marker agreement
therefore provides supporting evidence of shortcut reliance, not a complete
explanation of every error.

### Test loss

Cross-entropy measures the probability assigned to the correct clothing class;
confident mistakes can produce very large losses even when accuracy is nonzero.
These are mean losses over the same 10,000 test images, rounded to four decimals.

| Training condition | No marker | Matching marker | Cyclic wrong marker | Random wrong marker |
| --- | ---: | ---: | ---: | ---: |
| Clean | 0.2683 | 0.2490 | 0.2431 | 0.2701 |
| 100% matching | 61.1402 | 0.0059 | 13.7068 | 47.1144 |
| 75% matching / 25% wrong | 0.5859 | 0.0794 | 0.1586 | 0.4349 |
| 50% matching / 50% wrong | 0.3721 | 0.1778 | 0.1948 | 0.3085 |

Source: [full-precision test losses](reports/reliability-run1/test_results.csv).
Lower marker reliability reduced the very large losses observed when the
100%-matching model encountered absent or random wrong markers. This is
consistent with fewer extreme confident errors; no separate calibration study
was performed.

### Discussion

The primary descriptive measure was the accuracy drop from matching markers to
no markers. This fell from **80.57 percentage points** for the 100%-matching
model to **15.36 points** at 75% reliability and **6.17 points** at 50% reliability.
The drop from matching to random wrong markers likewise fell from **82.70** to
**12.75** to **4.88 points**. This supports reduced marker dependence when training
markers are less reliable in this run. It does not establish that marker reliance
was eliminated: the 50% model still scored below the clean model without markers
(87.55% versus 90.06%) and benefited from correct markers.

There is also a tradeoff: reducing training marker reliability improved robustness
to absent or incorrect markers, while lowering accuracy with perfectly matching
markers. High matching-marker accuracy alone is therefore an incomplete measure
of this task's robustness.

The 100%-matching model's accuracy differed sharply between cyclic wrong markers
(72.24%) and random wrong markers (17.18%). This shows that the choice of wrong
marker intervention materially affects the conclusion. The cyclic rule usually
moves to an adjacent grayscale shade; random wrong markers cover a broader range
of shade differences. That is a possible explanation, not an isolated causal
finding: shade distance was not independently controlled.

### Limitations

These remain single-seed comparisons with no repeated-run uncertainty estimates.
Random wrong markers explicitly exclude the correct class, so they are not
independent of the true label. The 50% and 75% training markers still contain
label information; this is not a label-independent-noise experiment. Removing a
marker also changes the image distribution and may restore occluded clothing
pixels. Additional seeds and a label-independent marker control are possible
future work, not completed experiments.

### Evidence and verification

All sixteen reported accuracies were checked against their saved per-image
predictions. Each confusion matrix contains 10,000 observations. Test labels,
image ordering, and random wrong-marker assignments were identical across the
four models. The six original model/condition accuracies and losses were
reproduced. All seven automated tests passed, covering the original workflow,
exact/reproducible partial-marker assignments, preservation of labels and source
pixels, and rejection of a changed checkpoint before test data access.

These checks validate implementation mechanics and consistency of saved
artifacts; they do not provide repeated-run statistical evidence.

- [Frozen protocol, environment, assignment seeds, and checkpoint hashes](reports/reliability-run1/protocol.json).
- [Accuracy-drop measurements](reports/reliability-run1/marker_effects.csv).
- [75% training history](reports/reliability-run1/reliability_75/history.csv) and
  [learning curves](reports/reliability-run1/reliability_75/learning_curves.png).
- [50% training history](reports/reliability-run1/reliability_50/history.csv) and
  [learning curves](reports/reliability-run1/reliability_50/learning_curves.png).
- Per-image predictions and all sixteen confusion matrices in
  [the report folder](reports/reliability-run1/).

The two new checkpoints and the protocol written before training are stored
locally in `results/reliability-run1/training/` (Git-ignored). No original model
or report was overwritten. See the README for commands to repeat the extension
in new folders.

### Report-ready conclusion

In this controlled Fashion-MNIST experiment, models trained with less reliable
class-linked markers were more robust to marker removal and random marker
corruption. Reducing training reliability from 100% to 50% increased unmarked
test accuracy from 19.31% to 87.55% and reduced the matching-to-unmarked accuracy
gap from 80.57 to 6.17 percentage points. However, the clean-trained model still
performed best on unmarked images at 90.06%, and the partially marked models
continued to benefit from correct markers. The results suggest that weakening
a shortcut during training can reduce reliance on it, while the large difference
between cyclic and random wrong-marker outcomes shows why robustness should be
tested using more than one corruption rule. These findings are exploratory and
limited to one seed, architecture, training budget, and marker design.
