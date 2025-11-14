# Evaluation

This section summarizes how the current application evaluates the XGBoost price prediction model and the sentiment pipeline, based strictly on the code in `modules/model_trainer.py`, `modules/explainer.py`, `modules/sentiment_analyzer.py`, and the generated PDF structure in `modules/pdf_generator.py`.

## Performance metrics (regression)

The model is a regressor that predicts the next day's close price, so regression metrics are used (not classification metrics like accuracy/F1).

- Mean Absolute Error (MAE)
  - Definition: $\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |\hat{y}_i - y_i|$
  - Interpretation: Average absolute error in rupees (₹). Lower is better and easy to interpret directly as typical price error.

- Root Mean Squared Error (RMSE)
  - Definition: $\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i)^2}$
  - Interpretation: Penalizes larger errors more than MAE. Lower is better; same unit (₹).

- Coefficient of Determination (R²)
  - Definition: $R^2 = 1 - \frac{\sum(\hat{y}_i - y_i)^2}{\sum(y_i - \bar{y})^2}$
  - Interpretation: Share of variance explained by the model. 1.0 is perfect, 0.0 means no better than predicting the mean; negative values indicate worse than mean.

Where these appear in code:
- Computed in `StockPredictor.train()` after fitting: `mean_absolute_error`, `mean_squared_error` (for RMSE), and `r2_score`.
- Reported to the Streamlit UI; not currently embedded in the PDF output (PDF focuses on summary, sentiment, and explanation).

## Cross-validation strategy (current)

- Holdout validation: `train_test_split(test_size=0.2, random_state=42)` in `StockPredictor.train()`.
- An `eval_set=[(X_test, y_test)]` is passed to XGBoost for monitoring but early stopping is disabled.
- Important note (leakage risk): Standardization is performed in `prepare_data()` on the full dataset before the split (`StandardScaler().fit_transform(X)`), which introduces a small train→test information leak. For stricter evaluation, the scaler should be fit on `X_train` only, then applied to `X_test`.
- No k-fold or time-series cross-validation is implemented at present.

Recommended upgrade (future work):
- Use `TimeSeriesSplit` (expanding window) to respect temporal order and average metrics across folds.
- Enable early stopping (e.g., `early_stopping_rounds=50`) using a validation set drawn from the tail of the training window.
- Fit the `StandardScaler` on the training subset per fold to avoid leakage.

## Results and discussion

What the app reports now:
- After training, the UI displays MAE, RMSE, and R² for the 20% holdout set.
- The PDF (`generate_pdf_report`) summarizes: Current Price, Predicted Price (Next Day), Expected % Change, Recommendation, and Model Confidence; it does not include MAE/RMSE/R² yet.
- SHAP-based explanations are generated post-prediction (see `modules/explainer.py`), with top feature contributions and grouped importances visible in the app.

Interpretation guidance:
- MAE (₹): Directly comparable to price levels; e.g., MAE of ₹10 on a ₹2,000 stock is a 0.5% typical absolute error.
- RMSE (₹): If RMSE is notably larger than MAE, errors contain heavier tails (occasional larger misses).
- R²: Values closer to 1 indicate better fit; negative values suggest the model underperforms a naive mean baseline for the evaluation split.

Contextual factors impacting results:
- Feature coverage: Missing features at inference are filled with zeros to maintain compatibility with saved models. This can dampen performance for some tickers/dates.
- Sentiment availability: If no articles are found, sentiment features default to neutral/zero, reducing potential lift from news signals.
- Data leakage caveat: Full-dataset scaling before the split can slightly inflate reported test performance; adopting per-split scaling will provide a truer estimate.

Suggested reporting enhancement:
- Add MAE/RMSE/R² to the PDF Summary table.
- Log the evaluation window dates to make the validation period explicit (helpful for time-series).
- Optionally compute MAPE for a scale-free percentage error: $\text{MAPE} = \frac{100}{n} \sum \left|\frac{\hat{y}_i - y_i}{y_i}\right|$.

## Sentiment pipeline notes

- FinBERT produces per-article class probabilities (positive, negative, neutral). The app records per-article confidence as `max(probabilities)` and aggregates a continuous score `positive_prob − negative_prob` averaged over articles.
- The overall label thresholds are: > 0.2 → Bullish, < −0.2 → Bearish, else Neutral.
- No supervised evaluation (accuracy/F1 against labeled news) is part of the current code. If labeled data becomes available, add a small validation set to compute Precision/Recall/F1 for sentiment classification.
