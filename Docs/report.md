# Raw Signals or Engineered Features? A Subject-Held-Out Comparison of MLP, CNN, LSTM, and Transformer Models for Smartphone Activity Recognition

**Artem Iakuba · Jack Albert · Stiofan Condon**
CSC 671/871 Deep Learning, San Francisco State University (Team 5)
Fall 2026

---

## Abstract

The UCI *Human Activity Recognition Using Smartphones* dataset ships the same 10,299 windows in two forms: 561 hand-engineered features, and raw 9-channel sensor signals. We used this to test one question: do deep models trained on the raw signals beat a small MLP trained on the precomputed features?

We trained four architectures (MLP on features; CNN, LSTM, and Transformer on raw signals), each in a baseline and tuned configuration, under one protocol: subject-disjoint split (17 train / 4 validation / 9 test subjects), Adam, cross-entropy, 20 epochs, seed 0, checkpoint picked by validation accuracy, test subjects scored once.

The answer is no. The MLP reached **95.2%** on held-out subjects against **92.5%** for the best raw-signal model (tuned CNN), 91.3% for the Transformer, and 89.6% for the LSTM, while training 5x to 22x faster per epoch. A second finding was unplanned: validation accuracy ranked the models in nearly the reverse of their test order, being optimistic by 2.0 to 2.5 points for the feature model but 5.4 to 10.3 points for every raw-signal model. Across all eight runs, 53% to 68% of errors were one confusion: sitting versus standing.

---

## 1. Introduction

Human activity recognition labels short windows of body-worn sensor data with the activity performed, supporting fitness tracking, fall detection, and gait monitoring on hardware phones already carry.

The classical pipeline is hand-engineered: window the signal, compute statistical and spectral descriptors, classify the resulting vector. The deep-learning claim is that this step is unnecessary, because a network given the raw signal will learn better representations.

**Research question: do models trained on raw signals outperform an MLP trained on the precomputed 561 features?**

The UCI dataset suits this test because both representations come from identical windows. We hold the data, split, optimizer, epoch budget, seed, and selection rule fixed, so only the input representation and architecture vary. Secondary goals: compare convolution, recurrence, and attention fairly on raw signals, and measure cost in parameters, time, and memory.

Splits are by subject throughout. A deployed system sees new people, and if windows from one person appear in both training and test, which is easy to do accidentally when consecutive windows overlap by 50%, a model can memorize that person's gait and the reported accuracy becomes meaningless.

---

## 2. Dataset and preprocessing

### 2.1 The data

Thirty volunteers aged 19 to 48 wore a Samsung Galaxy S II at the waist while performing six activities, with accelerometer and gyroscope sampled at 50 Hz. The providers denoised the signals, split the accelerometer trace into gravity and body components with a 0.3 Hz Butterworth filter, and segmented the result into 2.56-second windows of 128 readings with 50% overlap, giving **10,299 windows**.

| Activity | Label used here | Windows |
|---|---|---|
| WALKING | Walking | 1,722 |
| WALKING_UPSTAIRS | Upstairs | 1,544 |
| WALKING_DOWNSTAIRS | Downstairs | 1,406 |
| SITTING | Sitting | 1,777 |
| STANDING | Standing | 1,906 |
| LAYING | Lying | 1,944 |

Class imbalance is mild (1.38x between the largest and smallest class), so we did not reweight the loss. We report accuracy with per-class F1 alongside.

### 2.2 Two input representations

**Features:** a 561-dimensional vector per window of time-domain statistics, FFT-derived descriptors, and inter-axis correlations, distributed already scaled to [-1, 1].

**Raw:** a 9 x 128 tensor per window. Nine channels (body acceleration xyz, gyroscope xyz, total acceleration xyz) by 128 time steps.

### 2.3 Subject-based split

We partitioned the 30 subjects, not the windows, and fixed the split in `Data/Splits/subjects.json`.

| Split | Subject IDs | Subjects | Windows |
|---|---|---|---|
| Train | 1, 5, 6, 7, 8, 11, 14, 16, 17, 19, 23, 25, 26, 27, 28, 29, 30 | 17 | 5,954 |
| Validation | 3, 15, 21, 22 | 4 | 1,398 |
| Test (held out) | 2, 4, 9, 10, 12, 13, 18, 20, 24 | 9 | 2,947 |

This is 58 / 14 / 29 percent by window count. It is not the official UCI split; we pooled both official files and re-partitioned so a validation group of subjects existed without touching the test subjects.

![Dataset composition](figures/dataset_overview.png)

**Figure 1.** Left: class counts per split, balanced despite splitting by subject. Right: windows per subject (281 to 409, median 342), colored by split.

### 2.4 Preprocessing

One step, applied the same way to both representations: **z-score standardization using training-subject statistics only**, then applied unchanged to validation and test.

* Features: per-feature mean and standard deviation over the 5,954 training windows.
* Raw: per-channel mean and standard deviation pooled over samples and time, so only channel scale is equalized and temporal shape is preserved.

A constant of 1e-6 is added to each standard deviation. Using training subjects only is what keeps the held-out score honest; full-dataset statistics would leak test-subject information into every model. No resampling, filtering, or augmentation was applied.

### 2.5 What the data looks like

![Example raw windows](figures/signal_examples.png)

**Figure 2.** One body-acceleration window per activity, same subject. Vertical scales differ by about two orders of magnitude between rows: dynamic activities swing over ±0.5 g with clear gait periodicity, while static postures sit within ±0.015 g of zero. Separating walking from stairs is a question of waveform shape; separating sitting from standing depends on gravity-derived orientation instead.

![Two-dimensional view of the test subjects](figures/feature_space.png)

**Figure 3.** PCA of the held-out test windows. Left: the 561 features, where PC1 alone (50% of variance) separates dynamic from static. Right: raw signals summarized by per-channel mean and standard deviation. Both show the structure that dominates our results, and predict the confusion matrices in Section 5: Lying is trivially separable, the three walking activities overlap partially, and Sitting and Standing are heavily entangled.

---

## 3. Models

All four end in a linear layer producing six logits. Parameter counts are measured from the instantiated modules.

**MLP (features, 17,606 parameters).** `561 -> Linear(30) -> Sigmoid -> Linear(20) -> Sigmoid -> Linear(6)`, adapted from the course `mlp_xor` notebook. It has no notion of time; temporal structure reaches it only through the features.

**CNN (raw, 7,494 parameters).** `Conv1d(9->32, k=3) -> ReLU -> MaxPool1d(2) -> Conv1d(32->64, k=3) -> ReLU -> AdaptiveAvgPool1d(1) -> Linear(64->6)`. The smallest model here. Translation-invariant local pattern matching, so a gait cycle activates the same filters wherever it falls in the window.

**LSTM (raw, 19,590 parameters).** Single-layer unidirectional LSTM, hidden size 64, reading 128 steps of 9 features and classifying from the final hidden state.

**Transformer (raw, 73,286 parameters).** Reshape into 16 non-overlapping patches of 8 time steps, linear patch embedding to 64 dimensions, prepend a learned CLS token, add learned positional embeddings, then 2 pre-norm encoder layers (4 heads, FFN 128, dropout 0.1), classifying from CLS. Patching cuts the sequence from 128 to 16 positions, keeping attention cheap.

| Model | Input | Parameters | Inductive bias |
|---|---|---:|---|
| MLP | 561 features | 17,606 | none; features supply the structure |
| CNN | raw 9 x 128 | **7,494** | local, translation-invariant patterns |
| LSTM | raw 9 x 128 | 19,590 | sequential state over 128 steps |
| Transformer | raw 9 x 128 | 73,286 | global attention over 16 patches |

---

## 4. Experimental setup

### 4.1 Protocol

PyTorch 2.2 on CPU (Apple Silicon, 12 cores). Shared across all eight runs:

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Loss | Cross-entropy |
| Epochs | 20, no early stopping |
| Seed | 0 (`torch.manual_seed` and the DataLoader shuffle generator) |
| Model selection | Checkpoint at the highest validation accuracy |
| Test usage | Scored once, after selection, on the 9 held-out subjects |

Training shuffles; validation and test do not. Per-epoch losses and validation accuracy are logged to JSONL for the plots in Section 5.

`python3 -m Shared.evaluate` trains all eight configurations in subprocesses, copies the subject split next to the results so scoring cannot drift from training, and publishes `Output/Runs/eval/` only after all runs are trained and scored. Every number and figure in this report comes from one such artifact.

### 4.2 Baseline and tuned configurations

`Configs/baselines/` holds the settings each member started from; `Configs/tuned/` holds the settings after a small manual search. We ran no automated sweep: each model's owner varied learning rate and batch size by hand over a few trials and kept the best validation accuracy. Section 6.4 treats this as a limitation.

| Model | Baseline | Tuned | Change |
|---|---|---|---|
| MLP | lr 0.001, bs 64 | lr **0.003**, bs 64 | 3x learning rate |
| CNN | lr 0.001, bs 64 | lr 0.001, bs **32** | halved batch size, so 2x steps per epoch |
| LSTM | lr 0.001, bs 64 | lr **0.003**, bs 64 | 3x learning rate |
| Transformer | lr 0.001, bs 64 | identical | **none** |

> **Note on the Transformer.** `Configs/tuned/transformer.yaml` is semantically identical to the baseline, so with a fixed seed the "tuned" run is a bit-for-bit repeat and the two Transformer rows below are duplicates, not a tuning comparison. We report this rather than present the duplicate as a result. Its one benefit is a determinism check: both runs produced identical curves and an identical confusion matrix. The Transformer is the one model here that received no hyper-parameter search.

### 4.3 Cost measurement

Parameters, wall-clock seconds per epoch (mean over epochs 2 to 4, excluding warm-up), single-window inference latency, and peak resident memory, each measured in a fresh process on the same idle machine.

---

## 5. Results

### 5.1 Main table

From `Output/Runs/eval/test_accuracy.csv`. "Best epoch" is the epoch selected by validation accuracy; test accuracy is that checkpoint on the 9 held-out subjects (2,947 windows).

| Model | Input | Config | Best epoch | Val. acc | **Test acc** | Macro F1 | Val − test |
|---|---|---|---:|---:|---:|---:|---:|
| **MLP** | features | baseline | 19 | 97.21% | **95.18%** | 0.952 | +2.03 |
| **MLP** | features | tuned | 20 | 97.57% | 95.11% | 0.951 | +2.46 |
| CNN | raw | baseline | 19 | 96.35% | 90.94% | 0.909 | +5.41 |
| CNN | raw | tuned | 19 | 98.43% | **92.47%** | 0.924 | +5.96 |
| LSTM | raw | baseline | 15 | 98.50% | 88.19% | 0.882 | +10.31 |
| LSTM | raw | tuned | 15 | 98.86% | 89.62% | 0.898 | +9.24 |
| Transformer | raw | baseline | 3 | 99.14% | 91.31% | 0.914 | +7.83 |
| Transformer | raw | tuned † | 3 | 99.14% | 91.31% | 0.914 | +7.83 |

† duplicate of the baseline configuration, see Section 4.2.

Our preliminary figures (CNN 96.5%, LSTM 96.3%) are confirmed as *validation* numbers; CNN baseline validates at 96.35%. The saved-config results replace them, and the correction that matters is that the corresponding test accuracies are 5 to 10 points lower.

![Validation vs test accuracy](figures/accuracy_summary.png)

**Figure 4.** Left: validation accuracy at the selected epoch against held-out test accuracy. Right: the gap. The ordering nearly reverses. On validation: Transformer > LSTM > CNN > MLP. On test: **MLP > CNN > Transformer > LSTM.**

### 5.2 Training dynamics

![MLP training curves](figures/mlp_history.png)

**Figure 5.** MLP, the only clean convergence in the study. Tripling the learning rate reaches 96% validation by epoch 5 instead of epoch 13, roughly a 2.5x speed-up, after which the two runs land within 0.07 points of each other on test. Training loss drops below validation loss after epoch 12, a mild overfitting onset that never becomes severe at this size.

![CNN training curves](figures/cnn_history.png)

**Figure 6.** CNN. Validation accuracy is noisy, swinging up to 8 points between adjacent epochs, while both losses plateau near 0.1 to 0.2 after epoch 6. Halving the batch size doubles gradient updates per epoch, lifts best validation from 96.35% to 98.43%, and transfers into a real +1.5 point test gain. This is the clearest tuning win in the study.

![LSTM training curves](figures/lstm_history.png)

**Figure 7.** LSTM. Slowest start (62% at epoch 1), noisiest thereafter, with training-loss spikes at epochs 8 and 12 typical of recurrent instability. Both runs peak at epoch 15 and degrade after. The higher learning rate mainly buys faster early progress.

![Transformer training curves](figures/transformer_history.png)

**Figure 8.** Transformer. The two curves lie exactly on top of each other, confirming the duplicate configuration. Validation accuracy oscillates between 94% and 99% for all 20 epochs without settling, and the selected checkpoint is **epoch 3**, the first to hit a peak later matched but never beaten. Selecting from a signal this volatile is close to picking at random among its high points.

### 5.3 Where the errors are

![Confusion matrices](figures/test_confusion_matrices.png)

**Figure 9.** Held-out test confusion matrices. Color is the row-normalized percentage; labels are counts.

![Per-class F1](figures/per_class_f1.png)

**Figure 10.** Per-activity F1 on held-out subjects. Column structure is far stronger than row structure: which activity matters more than which model.

| Run | Errors | Sitting ↔ Standing | Within walking group | Dynamic ↔ static |
|---|---:|---:|---:|---:|
| MLP baseline | 142 | 87 (61%) | 51 (36%) | 1 |
| MLP tuned | 144 | 87 (60%) | 53 (37%) | 1 |
| CNN baseline | 267 | 178 (67%) | 78 (29%) | 7 |
| CNN tuned | 222 | 144 (65%) | 69 (31%) | 9 |
| LSTM baseline | 348 | 185 (53%) | 108 (31%) | 55 |
| LSTM tuned | 306 | 201 (66%) | 56 (18%) | 49 |
| Transformer both | 256 | 175 (68%) | 68 (27%) | 9 |

**Lying is solved.** Every model except the LSTM classifies all 537 Lying windows correctly; the LSTM misses 27, into Downstairs in the baseline and Upstairs when tuned, a gross dynamic/static error no other model makes.

**Sitting versus Standing dominates** every model's error budget. Best is the MLP at 87 confusions, worst the LSTM at 201 and the Transformer at 175.

**The walking triplet is moderately hard,** mostly Upstairs confused with Downstairs: stair gaits of similar cadence differing mainly in vertical acceleration.

### 5.4 Computational cost

Isolated processes, same idle 12-core CPU, seconds per epoch averaged over epochs 2 to 4.

| Model | Config | Parameters | s/epoch | 20 epochs | Inference | Peak RSS |
|---|---|---:|---:|---:|---:|---:|
| MLP | baseline | 17,606 | **0.07** | ~1.4 s | **0.004 ms/window** | **364 MiB** |
| MLP | tuned | 17,606 | 0.07 | ~1.4 s | 0.004 ms/window | 354 MiB |
| CNN | baseline | **7,494** | 0.33 | ~6.6 s | 0.017 ms/window | 568 MiB |
| CNN | tuned (bs 32) | 7,494 | 0.45 | ~9.0 s | 0.017 ms/window | 561 MiB |
| LSTM | baseline | 19,590 | 1.54 | ~31 s | 0.057 ms/window | 585 MiB |
| LSTM | tuned | 19,590 | 1.57 | ~31 s | 0.059 ms/window | 585 MiB |
| Transformer | baseline | 73,286 | 0.91 | ~18 s | 0.028 ms/window | 655 MiB |
| Transformer | tuned | 73,286 | 0.91 | ~18 s | 0.028 ms/window | 648 MiB |

The MLP trains 5x faster than the CNN, 13x faster than the Transformer, and 22x faster than the LSTM, with the lowest latency and smallest footprint, on top of the best accuracy. The LSTM is the most expensive despite a quarter of the Transformer's parameters, because its 128 sequential steps cannot be parallelized while the Transformer's 16 patches can.

One caveat: the MLP's advantage is measured after the 561 features exist. Computing them is real work a deployed system would pay for at inference time, and the 0.004 ms figure excludes it.

---

## 6. Discussion

### 6.1 Answering the research question

**No.** The best raw-signal model (CNN tuned, 92.47%) trails the best feature result (MLP baseline, 95.18%) by 2.71 points, or 80 extra errors out of 2,947 windows. All six raw-signal runs scored below both MLP runs.

The gap exceeds our pipeline's sensitivity: the two MLP configurations differ by a 3x learning rate yet land within 0.07 points of each other on test.

The honest reading is narrower than "features beat deep learning." It is that with 5,954 training windows from 17 subjects, a 20-epoch budget, and a shallow search, hand-engineered features win. The 561 features encode decades of domain knowledge (spectral energies, jerk signals, gravity orientation) computed exactly and for free. A 7,494-parameter CNN is asked to rediscover that from 5,954 examples and lacks the data to do it. Heavily tuned deep models in the literature do reach the mid-90s here, so this is a verdict about our data and budget regime, not a general one.

Among raw-signal models the ordering is **CNN > Transformer > LSTM**. Convolution's locality and translation invariance is the right prior for a quasi-periodic gait signal, and it wins with the fewest parameters of any model here. The Transformer has ten times the CNN's parameters and a weaker prior. The LSTM is worst and most expensive: funnelling 128 steps through one 64-unit state is a hard bottleneck, and it is the only model making gross dynamic/static errors.

### 6.2 Validation ranked the models backwards

Figure 4 shows validation and test ordering the architectures in opposite directions. The Transformer had the highest validation accuracy of all eight runs (99.14%) and placed third on test; the MLP had the lowest (97.21%) and won. Selecting an architecture on validation accuracy alone would have picked the wrong one.

Two causes. First, **the validation set is small and has only four subjects.** At 1,398 windows one window is 0.07 points, so 99.14% and 98.86% differ by four windows, well inside noise, and four subjects is a tiny sample of inter-person variability.

Second, **the raw-signal models overfit to subject identity in a way the feature model cannot.** The validation-minus-test gap is 2.0 to 2.5 points for the MLP but 5.4 to 10.3 for every raw-signal model. Raw signals carry idiosyncratic gait, stride length, and device mounting angle, and a model with direct access to the waveform latches onto those cues, which helps on subjects it has seen and transfers poorly to new ones. The 561 features aggregate each window into orientation- and scale-normalized statistics, discarding much of that identity signal, so the feature pipeline acts as a regularizer against subject overfitting.

This also explains the Transformer's selected epoch of 3: its validation curve oscillates 5 points epoch to epoch for all 20 epochs, so the argmax picks the luckiest epoch rather than the best model.

The recommendation: validate with more subjects, ideally grouped cross-validation rotating every subject through validation, and treat single-split validation accuracy as a weak signal for architecture choice.

### 6.3 Easiest and hardest activities

**Lying is easiest,** F1 1.00 for every model but the LSTM. It is the only activity where gravity points along a different body axis, so the mean of the total-acceleration channels separates it almost linearly, visible as the isolated cluster in Figure 3. **Walking** follows at F1 0.92 to 0.97, a large-amplitude periodic signal with distinctive cadence. **Upstairs and Downstairs** are moderate at 0.89 to 0.97, confused mostly with each other; the CNN's edge over the LSTM here fits convolution being suited to detecting gait-cycle shape regardless of phase.

**Sitting versus Standing is hardest,** F1 0.77 to 0.92 and 53% to 68% of all errors. Figure 2 shows why: both are static, so body-acceleration channels carry only noise, and the sole discriminating signal is torso inclination inferred from the gravity component of total acceleration, a few degrees of waist-sensor tilt varying with posture, clip position, and body shape. The MLP handles it best because the feature set contains explicit gravity-mean and angle features isolating exactly this cue, while the raw-signal models must learn an orientation estimate themselves and, with 17 training subjects, learn one that does not transfer. This single pair is where the engineered features earn their advantage; remove it and the spread between architectures collapses.

### 6.4 Limitations

1. **Dataset size and subject coverage.** 30 subjects, 17 for training, all aged 19 to 48 with the same phone at the same waist position. Nothing here establishes that conclusions hold for other ages, devices, sampling rates, or placements. The 4-subject validation set is the weakest link.
2. **Single seed, single split,** so no error bars. Given how much the raw-signal validation curves swing, run-to-run variance is plausibly 1 to 2 points: below the 2.71-point headline gap, but comparable to the tuning effects we report.
3. **Shallow hyper-parameter search.** Only learning rate and batch size, a few trials per model, and none at all for the Transformer. A fairer contest would give the raw-signal models the budget their larger hypothesis space demands, so our result is if anything biased in the baseline's favor.
4. **Fixed 20 epochs, no early stopping.** The MLP would likely benefit from more; the LSTM peaks at 15 and degrades.
5. **No augmentation** beyond the Transformer's dropout. Rotation, jitter, scaling, and time-warping target exactly the subject-overfitting problem in Section 6.2, so their absence is the most obvious missing control.
6. **Cost excludes feature computation,** as noted in Section 5.4.

---

## 7. Conclusion and future work

Under a strict subject-disjoint protocol, raw-signal models did not beat the engineered-feature MLP. The MLP reached 95.2% on nine held-out subjects against 92.5% for the best raw-signal model, while training 5x to 22x faster and using the least memory. Among raw-signal models, convolution's locality prior was most effective and most parameter-efficient, attention second at ten times the parameters, recurrence last and most expensive.

Three takeaways:

1. **Domain-engineered features remain a serious baseline in the small-data regime.** Deep learning's advantage over feature engineering is contingent on data scale, and this dataset is below the threshold.
2. **Model selection on a 4-subject validation set is unreliable in a direction that favors the wrong model.** The raw-signal models looked best precisely because they overfit subject identity, which a small validation set rewards and a held-out-subject test set punishes.
3. **The task is not uniformly hard.** One pair of static postures produced a majority of every model's errors, which aggregate accuracy alone would hide.

Future work:

* **Grouped cross-validation over subjects** with multiple seeds, replacing point estimates with confidence intervals and fixing the selection-noise problem at its root.
* **Actually tune the Transformer,** and give all raw-signal models a search budget comparable to their larger hypothesis space.
* **Augmentation targeted at subject invariance:** sensor-frame rotation, magnitude scaling, time warping, channel jitter.
* **A hybrid model** concatenating CNN embeddings with the 561 features, to test whether the representations are complementary.
* **Attack sitting versus standing directly,** with longer windows, an explicit gravity-orientation channel, or a two-stage static/dynamic classifier.
* **Cross-device validation** on a second dataset (MotionSense, PAMAP2, WISDM).

---

## 8. Team contributions

| Member | Contribution |
|---|---|
| **Artem Iakuba** | Data loading and exploration (`Data/data.py`, subject splits, normalization, caching); Transformer; final comparison |
| **Stiofan Condon** | MLP baseline and tuning; Transformer; final comparison |
| **Jack Albert** | CNN and LSTM models; Transformer; final comparison |
| **All members** | Evaluation harness, report, and slides |

---

## 9. References

1. D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz. *A Public Domain Dataset for Human Activity Recognition Using Smartphones.* ESANN, Bruges, 2013.
2. *Human Activity Recognition Using Smartphones*, UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones (DOI 10.24432/C54S4K).
3. S. Hochreiter, J. Schmidhuber. *Long Short-Term Memory.* Neural Computation 9(8):1735-1780, 1997.
4. A. Vaswani et al. *Attention Is All You Need.* NeurIPS, 2017.
5. A. Dosovitskiy et al. *An Image Is Worth 16x16 Words.* ICLR, 2021. Source of the patch-embedding and CLS-token design in Section 3.
6. D. P. Kingma, J. Ba. *Adam: A Method for Stochastic Optimization.* ICLR, 2015.
7. A. Paszke et al. *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS, 2019.
8. R. Mateescu. CSC 671/871 course materials, SFSU, 2026. The MLP architecture and plotting utilities are adapted from `mlp_xor.ipynb` and `dl_04_vectorized_perceptron.ipynb`.

---

## Appendix A

### A.1 Shared defaults

`learning_rate: 0.001`, `batch_size: 64`, `epochs: 20`, `seed: 0`. A YAML config overrides these in `training:` and passes constructor arguments in `model_args:`.

### A.2 Baseline configurations (`Configs/baselines/`)

| | MLP | CNN | LSTM | Transformer |
|---|---|---|---|---|
| learning_rate | 0.001 | 0.001 | 0.001 | 0.001 |
| batch_size | 64 | 64 | 64 | 64 |
| epochs | 20 | 20 | 20 | 20 |
| seed | 0 | 0 | 0 | 0 |
| model_args | `hidden_sizes: [30, 20]` | defaults | `hidden_size: 64` | `hidden: 64, layers: 2, heads: 4, dropout: 0.1, patch: 8` |

### A.3 Tuned configurations (`Configs/tuned/`)

| | MLP | CNN | LSTM | Transformer |
|---|---|---|---|---|
| learning_rate | **0.003** | 0.001 | **0.003** | 0.001 |
| batch_size | 64 | **32** | 64 | 64 |
| epochs | 20 | 20 | 20 | 20 |
| seed | 0 | 0 | 0 | 0 |
| model_args | `hidden_sizes: [30, 20]` | defaults | `hidden_size: 64` | `hidden: 64, layers: 2, heads: 4, dropout: 0.1, patch: 8` |

The Transformer's tuned column is identical to its baseline column.

### A.4 Per-activity F1 on held-out test

From `Output/Tables/per_class_metrics.json`, which also holds precision and recall.

| Run | Walking | Upstairs | Downstairs | Sitting | Standing | Lying | **Macro F1** |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP baseline | 0.972 | 0.952 | 0.964 | 0.904 | 0.921 | 0.997 | **0.9516** |
| MLP tuned | 0.968 | 0.951 | 0.965 | 0.905 | 0.920 | 0.997 | 0.9511 |
| CNN baseline | 0.960 | 0.919 | 0.943 | 0.801 | 0.836 | 0.996 | 0.9092 |
| CNN tuned | 0.973 | 0.928 | 0.937 | 0.846 | 0.862 | 1.000 | 0.9243 |
| LSTM baseline | 0.916 | 0.902 | 0.894 | 0.794 | 0.811 | 0.974 | 0.8821 |
| LSTM tuned | 0.955 | 0.912 | 0.964 | 0.773 | 0.807 | 0.974 | 0.8976 |
| Transformer baseline | 0.963 | 0.942 | 0.937 | 0.816 | 0.827 | 0.996 | 0.9135 |
| Transformer tuned | 0.963 | 0.942 | 0.937 | 0.816 | 0.827 | 0.996 | 0.9135 |

### A.5 Reproducing this report

```bash
# 1. Place the UCI archive at Data/Raw/UCI HAR Dataset/
# 2. Train all eight configurations and score the held-out subjects
python3 -m Shared.evaluate
# 3. Training-curve and confusion-matrix figures (Figures 5-9)
python3 -m Shared.plot_results
# 4. Supplementary figures (Figures 1-4, 10) and per-class metrics
python3 -m Shared.report_figures
```

This writes `Output/Runs/eval/test_accuracy.csv`, `Output/Runs/eval/test_metrics.json`, `Output/Tables/per_class_metrics.json`, `Output/Tables/dataset_stats.json`, and every figure in `Output/Figures/`, copied into `Docs/figures/` for this report. Section 5.4 costs were measured separately in isolated processes. Results are deterministic at seed 0 on CPU, as the duplicate Transformer runs confirm.
