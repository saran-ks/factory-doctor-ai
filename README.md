# Factory Doctor AI

**Diagnosing rotating machines from one second of vibration.** Factory Doctor combines mechanical
signal analysis with gradient-boosted trees to tell five machine states apart: healthy, imbalance,
misalignment, bearing fault and looseness.

Python 3.11 · NumPy · SciPy · scikit-learn · LightGBM · CatBoost · pytest

| Cross-validated result | Value |
|---|---:|
| Macro-F1, 20,000 records, 5 folds | **0.973** |
| Accuracy | 0.971 |
| Faults called healthy | 2.4% of faulty machines |
| Healthy machines flagged as faulty | 2.2% |

These are internal cross-validation results. They have not been confirmed on independent data
([why that matters](docs/EVALUATION.md#how-far-to-trust-these-numbers)).

## The problem

Every fault shakes a machine differently. An unbalanced rotor vibrates once per turn. A misaligned
shaft often vibrates twice per turn. Loose mounts excite many harmonics. A damaged bearing produces
short impacts whose repetition rate depends on the bearing's geometry, and these can be almost
invisible in an ordinary spectrum.

![Synthetic waveform, spectrum and envelope spectrum for each fault](docs/figures/fault_signatures.png)

## The approach

![System architecture](docs/figures/architecture.svg)

1. **Measure physics first.** Features are expressed relative to shaft speed and bearing geometry, so
   the same fault looks similar on a slow pump and a fast fan.
2. **Give models different views.** Four LightGBM-based learners and one CatBoost model each see a
   different subset of features.
3. **Combine them simply.** A regularized logistic regression stacks their 25 class probabilities.

Details: [methodology](docs/METHODOLOGY.md).

## What improved the model

Adding four physics-based feature groups to basic signal statistics raised Macro-F1 from 0.844 to
0.962 with the model held fixed. Shaft-order features did most of that, mainly by separating looseness
and misalignment. Bearing-frequency features helped bearing faults most.

![F1 by feature group and class](docs/figures/feature_groups.png)

Further signal models, a healthy/imbalance specialist and stacking then took cross-validated
Macro-F1 from 0.963 to 0.973. Stacking itself contributed only about 0.001.

![Confusion matrix, precision and recall](docs/figures/class_performance.png)

The errors matter more than the average: 336 of 580 mistakes are **missed faults**, over half of them
imbalance. [Evaluation](docs/EVALUATION.md) covers protocols, error analysis and limitations.

## Install

Requires Python 3.11. Tested on macOS with Apple Silicon only. The trained models (24 MB) are included.

```bash
git clone https://github.com/saran-ks/factory-doctor-ai.git
cd factory-doctor-ai
python3.11 -m venv .venv
source .venv/bin/activate
pip install ".[dev]"
```

LightGBM on macOS also needs the OpenMP runtime, for example from `brew install libomp`.

## Use

Run this from the repository folder. The signal is synthetic, so it shows how to call the package, not
how accurate it is.

```python
import numpy as np
from factory_doctor import FactoryDoctor, MachineMetadata

engine = FactoryDoctor.load("models/factory_doctor_v1")
machine = MachineMetadata(
    id="pump-07", machine_type="pump", rpm=1780, load_pct=70, power_kw=15,
    bearing_model="6205", sensor_mount="bearing_housing", age_years=4, temperature_c=48,
)

# 2,048 acceleration samples in g, taken at 2,048 Hz
t = np.arange(2048) / 2048
signal = 0.3 * np.sin(2 * np.pi * 1780 / 60 * t) + np.random.default_rng(0).normal(0, 0.03, 2048)

result = engine.predict(signal, machine)
print(result.predicted_label)
print(result.probabilities)

# Several records: signals of shape (records, 2048), one metadata entry each
results = engine.predict_batch(np.stack([signal, signal]), [machine, machine])
```

- Invalid input raises `ValidationError`. One invalid record rejects its whole batch, and
  `error.row_errors` lists every invalid row.
- Operating conditions outside the training range still give a prediction, with warnings.
- On an 8 GB M1 with two threads, one record takes about 61 ms, and 10,000 records took 380 s with a
  peak of 654 MB.

> The model files are pickled objects, which can run code when loaded. Checksums detect damaged files,
> not malicious ones. Load only bundles from a source you trust.

## Test

```bash
export FACTORY_DOCTOR_MODEL_DIR=models/factory_doctor_v1
pytest --require-model
python scripts/make_figures.py   # redraws the charts above
```

## Limitations

- Research software, not validated for production or safety-critical use.
- Knows only four machine types, two sensor mounts, six bearing models and one-second records.
- Assumes exactly one fault per machine and does not estimate severity or remaining life.
- Training code is not included in this release.

More in [limitations and reproducibility](docs/LIMITATIONS.md).

## Repository

```
src/factory_doctor/    inference package: signal processing, features, validation, model loading
models/                trained model bundle, 17 files verified by checksum on loading
tests/                 122 tests on synthetic inputs, 5 of them using the trained models
scripts/               figure generation and benchmark
docs/                  methodology, evaluation, limitations, aggregate results
```

## Data and license

The models were developed on the dataset of the *Factory Doctor* machine-learning challenge by
Hack4Hack. The dataset belongs to its organizers and is not included here.

The source code is released under the [MIT License](LICENSE). The trained models and the bearing
geometry table are published with permission but are **not** covered by it; see [NOTICE](NOTICE.md).
