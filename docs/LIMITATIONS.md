# Limitations and reproducibility

## Intended use

Studying and demonstrating vibration-based fault diagnosis. It is not intended for automatic shutdown,
safety decisions or unattended monitoring. A qualified person should review any diagnosis.

## Known limitations

| Area | Limitation |
|---|---|
| Scope | Four machine types, two sensor mounts and six bearing models. Anything else is rejected |
| Signal | Exactly 2,048 samples at 2,048 Hz, in g. A wrong unit, such as m/s², is **not** detected |
| Labels | One fault per record. Combined faults, severity and progression are not modelled |
| Missed faults | 2.4% of faulty machines were called healthy in cross-validation |
| Probabilities | Calibration has not been assessed, so treat them as scores rather than exact likelihoods |
| Range warnings | Based on the extremes seen in training, not on engineering limits |
| Concurrency | Use of one engine from several threads is untested |

## Numerical reproducibility

On 10,000 unlabelled records, the package predicts the same class as the original research pipeline
every time. This shows that the code was ported faithfully; it does not measure accuracy.

Probabilities agree within a tolerance of 1e-4 relative and 1e-5 absolute on 9,978 of those records.
The largest difference among the other 22 is 0.005. The cause is a set of cyclic features that measure
bands containing almost no signal, which makes them sensitive to the last bit of floating-point
rounding. Repeated runs on the same machine gave identical output. Other processors and operating
systems are untested and may show similar small differences.

## What you can reproduce

| Item | Possible from this repository |
|---|---|
| Feature extraction, validation and engine behaviour | Yes, with synthetic inputs |
| Charts, from the published aggregate results | Yes |
| Diagnoses | Yes, with the included models |
| Cross-validation scores and training | No. The data and training code are not included |

Dependencies are pinned because the models are serialized objects tied to specific library versions.
