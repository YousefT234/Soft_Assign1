# Member 3 – what I built and how to explain it

## Files
| File | What it does |
| --- | --- |
| `data/Dataset.h` | `TabularScaler` (Z-score / Min-Max), `Dataset::load_csv()` (cleaning, numeric/string label encoding, One-Hot targets), `split_and_scale()` (stratified train/val/test split) |
| `data/Metrics.h` | Classification metrics (`accuracy`, `confusion_matrix`, `macro_precision`, `macro_recall`, `macro_f1`, `weighted_f1`, `cross_entropy`) and regression metrics (`mse`, `rmse`, `mae`, `r2_score`) |
| `nn/ModelIO.h` | Pure C++17 JSON serializer and recursive-descent parser for saving/loading `NetworkConfig` + all layer `W` and `b` matrices with 17-digit precision |
| `nn/NeuralNetwork.h` | Implements `predict()`, `predict_classes()`, `evaluate()`, `save()`, `load()` |
| `tests/test_member3.cpp` | Unit checks for CSV loading, stratified split, leakage-free scaling, metrics, JSON save/load round-trip, and live `fetal_health.csv` smoke check (`test_member3`) |
| `data/datasets/fetal_health.csv` | Kaggle/UCI CTG Fetal Health dataset (2,126 raw rows / 2,113 unique after deduplication, 21 numeric features, 3 classes: `1.0` Normal [1,655], `2.0` Suspect [295], `3.0` Pathological [176]) |

## Dataset & Preprocessing Pipeline (`Dataset.h`)
1. **Load & clean:** Parses CSV lines (supports quoted cells, CRLF line endings, UTF-8 BOM), drops rows with missing/non-numeric tokens (`NA`, `NaN`, empty), and optionally removes duplicates.
2. **Target encoding:** Sorts unique class labels (`1.0`, `2.0`, `3.0` -> `0`, `1`, `2`) and creates a One-Hot matrix `(n_samples x 3)` matching `Softmax` + `cross_entropy`.
3. **Stratified split (70% / 15% / 15%):** Preserves the imbalanced class proportions (77.8% Normal, 13.9% Suspect, 8.3% Pathological) across `train`, `val`, and `test`. Deduplicating the 13 exact duplicate rows before splitting prevents train/test leakage.
4. **Scaling without data leakage:** `TabularScaler` computes `mean` and `std` (or `min` and `max`) strictly on `X_train`, then transforms `X_train`, `X_val`, and `X_test` with those exact parameters.

## Model Serialization (`ModelIO.h`)
- Writes JSON containing `"format"`, `"config"` (`NetworkConfig`), and `"layers"` (`n_in`, `n_out`, `activation`, `W`, `b`).
- Uses `setprecision(17)` (`max_digits10` for IEEE-754 `double`) so saved weights and biases reload bit-for-bit without rounding drift.
- On `load()`, validates the JSON schema, calls `config.validate()`, builds `NeuralNetwork(cfg)`, and loads saved `W` and `b` into each layer.

## Likely TA questions
- **Why fit the scaler on `X_train` only instead of the whole dataset?** Fitting on the entire dataset leaks validation/test mean and variance into training, making test accuracy artificially optimistic.
- **Why use a stratified split on Fetal Health?** The dataset is imbalanced (Pathological is only 176/2,126 ≈ 8.3%). A plain random split might leave very few Pathological samples in `val` or `test`, skewing evaluation.
- **Why report Macro-F1 alongside Accuracy?** On an imbalanced dataset, predicting only the majority class (`Normal`) already achieves ~80% accuracy. Macro-F1 weights all 3 classes equally so minority classes (`Suspect`, `Pathological`) matter.
- **Why 17 significant digits when saving weights to JSON?** An IEEE-754 `double` needs up to 17 decimal digits (`std::numeric_limits<double>::max_digits10`) to guarantee exact text round-tripping so predictions match after reload.
- **How does `evaluate()` connect to Member 4's GA?** `NeuroGeneticTuner::make_nn_evaluator()` calls `net.evaluate(X_val, y_val)` and reads `"accuracy"` (or `"macro_f1"` / `"mse"`) from the returned `map<string, double>`.

## Live changes the TA may ask for
- **Switch from Z-score to Min-Max scaling:** pass `ScalingMethod::MINMAX` to `ds.split_and_scale(...)`.
- **Change train/val/test ratios (e.g. 80/10/10):** change the first two arguments of `ds.split_and_scale(0.80, 0.10, ...)`.
- **Use Macro-F1 instead of Accuracy as GA fitness:** pass `"macro_f1"` to `NeuroGeneticTuner::make_nn_evaluator(..., "macro_f1")`.
- **Drop duplicate rows when loading:** pass `drop_duplicates = true` to `Dataset::load_csv(...)`.
