# Evaluation

All scores on this page come from saved predictions or confusion matrices. The aggregate values are in
[`results.json`](results.json), and `scripts/make_figures.py` draws the charts from that file.

## Protocols

| Used for | Protocol |
|---|---|
| Final model, model progression | Stratified 5-fold cross-validation on 20,000 records; predictions pooled across folds |
| Feature groups | One fixed 80/20 split, 4,000 validation records, the same HistGradientBoosting model throughout |

Macro-F1 is the main metric because it weights all five classes equally. Scores from the two protocols
are not directly comparable.

## Final model

Macro-F1 is **0.973** and accuracy 0.971. Fold scores range from 0.966 to 0.976.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Looseness | 0.987 | 0.983 | 0.985 |
| Misalignment | 0.984 | 0.977 | 0.981 |
| Bearing fault | 0.990 | 0.967 | 0.978 |
| Healthy | 0.944 | 0.978 | 0.961 |
| Imbalance | 0.970 | 0.950 | 0.960 |

The [confusion matrix](figures/class_performance.png) shows 580 errors:

- **336 missed faults**: faulty machines called healthy, 177 of them imbalance and 101 bearing faults.
- **127 false alarms**: healthy machines given a fault label, 96 of them imbalance.
- **117 wrong fault types**, such as looseness called misalignment.

Where a missed fault costs more than an inspection, the highest-probability class is not the right
decision rule. A lower threshold for flagging faults would suit better, but none has been tuned here.

Sensor position matters: the error rate is 3.5% for sensors on the motor base and 2.6% for sensors on
the bearing housing, where impacts are less attenuated.

## Model progression

![Model progression](figures/model_progression.png)

Better physical features account for most of the gain. The cyclic group did not improve the pooled
score. The stack's advantage over its best single input, 0.9730 against 0.9722, is small compared with
the spread between folds. A simpler system would give up little accuracy.

## How far to trust these numbers

- **Not independently validated.** No result here comes from a separate, labelled dataset.
- **Mildly optimistic.** The same folds guided many modelling decisions, so some selection bias is likely.
- **Label noise.** With about 1% of labels wrong, some counted errors may be correct predictions, and
  some correct ones may be errors.
- **One training/deployment difference.** A bearing-severity feature was log-scaled in training and
  cross-validation but not in the deployed pipeline. On a 500-record sample, switching between the two
  changed no predicted class. The scores above describe the training version.
- **One dataset.** Performance on other machines, sensors or sites is unknown.
