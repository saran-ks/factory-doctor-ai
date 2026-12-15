# Methodology

## Data

Training used 20,000 labelled records. Each has one second of acceleration (2,048 samples at 2,048 Hz,
in g) and eight metadata fields: machine type, speed, load, power, bearing model, sensor mount, age and
temperature. The classes are moderately imbalanced: 5,821 healthy records and 3,006 to 3,945 per fault.
The organizers state that about 1% of training labels are wrong.

One second gives a frequency resolution of 1 Hz. At 1,800 rpm the shaft turns at 30 Hz, so shaft
harmonics are well separated from each other, but mains hum at 50 and 100 Hz can fall on or near them.

## Features

Every model shares a 155-column base: 97 spectral and statistical features and 58 from explicit shaft
and bearing fits. Eleven further groups each target one physical question.

| Group | Columns | Question it answers |
|---|---:|---|
| Tones | 39 | How strong is each shaft order once mains hum and tachometer error are fitted jointly? |
| Robust | 71 | Do those amplitudes hold when outliers are down-weighted? |
| Dynamics | 32 | Are the shaft orders stable within the record? |
| Background | 19 | What noise remains after removing the fitted tones? |
| Comb | 42 | Is there energy spaced at bearing defect rates across the resonance range? |
| Cyclic | 70 | Is high-frequency vibration modulated at those rates? |
| Resonance | 11 | Where is the structural resonance excited by impacts? |
| Impact | 42 | Do impacts repeat at a consistent interval? |
| Modulation | 42 | Are individual harmonics modulated in amplitude or phase? |
| Orbit | 39 | What is the median waveform over two shaft turns? |
| Joint fit | 18 | Do bearing lines add anything once shaft and mains are explained? |

Two design choices recur:

- **Frequencies are normalized by shaft speed and bearing geometry**, not fixed in Hz.
- **Competing explanations are fitted together.** At 1,500 rpm the second shaft harmonic lies exactly
  at 50 Hz. Measuring either one alone would credit it with both.

A further set of features compares temperature and shaft amplitudes with what a Huber regression,
fitted on healthy machines, expects at the same load, speed, power and age.

## Models

| Base learner | Algorithm | Columns | Groups added to the shared base |
|---|---|---:|---|
| Operating condition | LightGBM | 432 | tones, comb, cyclic, robust, dynamics, background, condition |
| Rotational pair | LightGBM + specialist | 306 | tones, comb, cyclic |
| Resonance | LightGBM | 247 | tones, comb, resonance |
| Bearing | LightGBM | 307 | tones, comb, impact, resonance, joint fit |
| Broad view | CatBoost | 388 | tones, comb, modulation, orbit, impact, resonance, joint fit |

Healthy and mildly unbalanced machines are the hardest pair. A binary LightGBM **specialist**
redistributes probability between those two classes, only when they are the base model's top two, and
with a weight of 0.33. The other three classes are unaffected.

The five learners' probabilities feed a multinomial **logistic regression** (C = 0.15). A small
linear model suits inputs that are few and highly correlated.

## Approaches that did not help

| Experiment | Outcome |
|---|---|
| CNN on raw and spectral inputs | 0.944 Macro-F1 on the fixed split, below the tree models |
| Down-weighting suspected label errors | No improvement (pooled change of -0.0003) |
| Hyperparameter search and bagging | Within cross-validation noise |
| Cyclic modulation features | 0.9714 with them, 0.9718 without, on pooled folds |
