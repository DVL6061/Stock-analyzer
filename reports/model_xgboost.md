# Model Development

## Architecture: XGBoost Model

- Core Concept: An ensemble of decision trees trained via gradient boosting to minimize prediction error.
- Process: Trees are built sequentially; each new tree focuses on correcting residual errors from the previous ensemble.
- Result: Many weak learners (shallow trees) combine into a single, strong and robust regressor suitable for non‑linear tabular data.

---

## Training Strategy (as implemented in `modules/model_trainer.py`)

1. Data Preparation (`StockPredictor.prepare_data`)
   - Fetch historical prices (2y), fundamentals, and sentiment.
   - Engineer technical + fundamental + sentiment features and create the `Target` (next-day close).
   - Drop rows with NaN; replace inf, filter only finite rows.
   - Fit a `StandardScaler`; transform features; assert all values are finite.
2. Train/Test Split (`StockPredictor.train`)
   - `train_test_split` with `test_size=0.2`, `random_state=42`.
3. Model Configuration
   - `xgboost.XGBRegressor` instantiated with fixed, conservative hyperparameters (listed below) and `objective='reg:squarederror'`.
   - `base_score` set to the training-target mean to stabilize early predictions.
4. Fitting and Validation
   - Fit on training data; supply `(X_test, y_test)` as an eval set (no early stopping enabled).
   - Post-fit evaluation on test set: MAE, RMSE, R² are computed and displayed.
5. Persistence (`StockPredictor.save_model`)
   - Save model, scaler, and the exact feature name list to `models/` and write metadata JSON.
6. Loading & Sanity Check (`StockPredictor.load_model`)
   - Restore model/scaler/features; attempt to construct `shap.TreeExplainer` to catch corrupted/unsupported boosters; if it fails, cached files are removed and retraining is triggered by the caller.
7. Inference Guardrails (`StockPredictor.predict`)
   - Validate/reshape inputs, scale with the saved `StandardScaler`, check finiteness, and return a float prediction; invalid inputs short‑circuit to 0 with user-visible warnings.

---

## Hyperparameters Used in Code (fixed values)

- n_estimators: 500
- learning_rate: 0.05
- max_depth: 5
- subsample: 0.8
- colsample_bytree: 0.8
- objective: `reg:squarederror`
- base_score: mean of `y_train` (computed at runtime)
- random_state: 42
- n_jobs: -1
- verbosity: 0

> Note: There is no GridSearchCV in the current training flow; the model uses the above fixed values. A tuning step can be added later if desired.

---

## Why This Design Works

- Gradient boosting captures complex, non‑linear patterns common in financial time series features.
- Standardization + strict NaN/Inf filters give stable training and predictable inference.
- Persisting the feature ordering prevents scaler/shape mismatches at prediction time.
- SHAP sanity checks at load time improve explainability reliability in the app.

---

## Code Pointers

- Class: `StockPredictor` — `modules/model_trainer.py`
  - Data prep: `prepare_data`
  - Train: `train`
  - Predict: `predict`
  - Save/Load: `save_model`, `load_model`
- Model retrieval: `get_or_train_model(ticker)` — loads cached model or trains a new one.
