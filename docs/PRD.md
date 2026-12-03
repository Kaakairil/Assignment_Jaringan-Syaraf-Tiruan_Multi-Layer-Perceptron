# PRD — Filter13: Crop Recommendation MLP across 3 Frameworks

Project: JST (Jaringan Syaraf Tiruan) Meet 09 — PBL Eps. 2, Multi Layer Perceptron.
Member variant: Filter13 (member: Farezal Rifky).
Date: 2026-12-03.

## 1. Intent & Why

Course assignment requires the group to produce the best MLP classifier for the
crop recommendation dataset, trained and evaluated across 3 proportional
train/test splits, with every experiment logged for the group Google Sheet.
Each member owns a variant; this one is **Filter13** — filter-method feature
selection (ANOVA F-test + mutual information), matching the reference
notebook `terms/Farezal_PBl_2_taek.ipynb` ("how am I coding").

This variant is implemented **three times**, once per framework, so results can
be compared across implementations of the identical protocol:

1. `sklearn/` — scikit-learn `MLPClassifier` (reference / benchmark)
2. `pytorch/` — hand-built MLP in PyTorch
3. `keras/` — Keras (TensorFlow) `Sequential`

## 2. Goals

- Identical experiment protocol across all 3 frameworks; only the MLP
  implementation differs.
- Full results CSV per framework with the exact columns of the reference
  notebook, so it pastes straight into the group Google Sheet.
- All presentation deliverables covered: split proportions, preprocessing
  steps, architecture, hyperparameters, best model per split, hardest class.

## 3. Non-Goals

- Only MLP may be the classifier (course rule; other methods only for
  preprocessing/selection).
- No deep tuning beyond the required grid (6 learning rates × 3 activations).
- No feature engineering beyond filter selection.
- No `Unnamed: 0` column — it is a row ID only.

## 4. Anti-Goals (failure even if it "works")

- Results tables whose columns don't match the reference notebook's format.
- Train data leaking into test data (splits must be independent, stratified).
- Scaler fitted on test data.
- Frameworks using different features, splits, or seeds than each other.

## 5. Constraints

- Epochs locked at `max_iter=50` for every run.
- Learning-rate grid (6): `0.0001, 0.001, 0.005, 0.01, 0.05, 0.1`.
- Activation grid (3): `relu`, `tanh`, `sigmoid` (sklearn: `logistic`).
- Seed `42` everywhere (splits, weight init, scaler, MI computation).
- Architecture fixed: `(32, 16)` hidden layers, adam solver, batch size 200.

## 6. Data

- `data/crop_dataset.csv` — 69,718 rows × 14 columns.
- 12 real features: N, Fe, Mn, S, Mg, C, P, K, temperature, humidity, ph,
  rainfall. Drop `Unnamed: 0` (ID). Target: `label` (22 balanced crops,
  3,169 rows each). No missing values, no duplicates.

## 7. "Filter13" Feature Selection

Name of the variant, not a column count. Protocol (from reference notebook):

1. Drop `Unnamed: 0`.
2. Run `f_classif` (ANOVA F-test) and `mutual_info_classif` on all 12
   features vs `label`.
3. Features with `p-value < 0.05` are "Berguna" (useful); the rest are noise.
4. Train on the useful set — expected: N, P, K, temperature, humidity, ph,
   rainfall (7 features); Fe, C, S, Mg, Mn score near-zero → dropped.
5. Print the selection table in every framework's output for the report.

## 8. Shared Experiment Protocol (all frameworks)

- 3 stratified splits, seed 42: 50:50, 60:40, 70:30 (train:test).
  Train and test row sets disjoint; every row used; per-class proportions
  preserved.
- `StandardScaler` fit on train only, applied to both.
- Grid: 6 learning rates × 3 activations, epoch max 50 → 18 configs ×
  3 splits = 54 runs per framework, 162 runs total.
- Metrics per run:
  - MSE Train — mean squared error of predicted probabilities vs one-hot
    labels, on train data
  - Accuracy Train
  - Accuracy Test
  - Precision Test (macro, zero_division=0)
  - Recall Test (macro, zero_division=0)
  - F1 Test (macro, zero_division=0)
- Per framework outputs:
  - `hasil_<framework>_lr_x_aktivasi.csv` — one row per (split, activation,
    learning rate), columns matching the reference notebook.
  - Best run per split (min MSE Train, then max F1).
  - Hardest class per split (lowest per-class F1) + top misclassification
    pairs from the confusion matrix.
- Comparison summary across frameworks (best per split per framework).

## 9. Per-Framework Notes

- **sklearn/** — `MLPClassifier(hidden_layer_sizes=(32,16), solver='adam',
  max_iter=50, batch_size=200, random_state=42)`. Activations via the
  `activation` string (`relu`, `tanh`, `logistic`). Closest mirror of the
  reference notebook.
- **pytorch/** — `nn.Sequential(Linear(7,32), Act, Linear(32,16), Act,
  Linear(16,22))`, `CrossEntropyLoss`, `torch.optim.Adam(lr=...)`, 50 epochs,
  batch 200, seed 42. Activation chosen by config dict. Probabilities for MSE
  via softmax on train set.
- **keras/** — `Sequential([Dense(32,act), Dense(16,act), Dense(22,softmax)])`,
  `categorical_crossentropy`, `Adam(learning_rate=...)`, 50 epochs, batch 200,
  seed 42. Activations via string (`relu`, `tanh`, `sigmoid`).

MSE Train is computed identically in all three: mean((predict_proba(train) −
one_hot)^2) over train rows and 22 output classes.

## 10. Repository Layout

```
Filter13/
├── data/crop_dataset.csv
├── terms/                      # assignment + reference notebook
├── docs/PRD.md                 # this document
├── sklearn/                    # run: python sklearn/main.py
├── pytorch/                    # run: python pytorch/main.py
├── keras/                      # run: python keras/main.py
```

Each framework folder holds `main.py` (self-contained) and writes its results
CSV inside its own folder (e.g. `sklearn/hasil_sklearn_lr_x_aktivasi.csv`).

## 11. Open Items (builder's discretion)

- Exact CSV column names mirror the reference notebook's
  `hasil_farezal_lr_x_aktivasi.csv`: Nama, Split, Aktivasi, Learning Rate,
  Fitur, Arsitektur, Hyperparameter, Seed, MSE Train, Accuracy Train,
  Accuracy, Precision, Recall, F1 Score.
- `Nama` field set to "Farezal Rifky" as in the notebook.
