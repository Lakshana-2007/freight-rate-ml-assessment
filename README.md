# Freight Rate Prediction

Predicts `posted_rate` for truckload freight. Final model: **robust log-linear backbone (Huber) + gradient boosting
(L1 loss) on its residuals**, trained on `log(rate)`.

## Run
```bash
python -m pip install -r requirements.txt
python src/train.py          # CV, cold-start check, writes validation_predictions.csv and fills data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python src/verify_submission.py   # independent checks of the submission files + runs score.py
```
Evidence scripts (optional; `pip install -r requirements-experiments.txt` for CatBoost):
```bash
python src/compare_catboost.py                       # CatBoost vs hybrid on identical folds (~2 min)
python src/cold_start.py --seeds 1 2 3 4 5           # repeated leave-city-group-out (~2 min per seed)
python src/cold_start.py --aggregate
python src/label_noise.py                            # evidence for the glitch / AUC / clean-MAE claims
```
Outputs: `validation_predictions.csv`, `scorer_results/candidate_december.png`, `outputs/cv_summary.csv`, `outputs/cold_start.csv`.
Runtime: ~1-2 minutes on a laptop. `data/` holds the provided CSVs (rename of the provided files: `train_test.csv`, etc.).

## Layout
- `src/features.py` - cleaning + features (no labels used)
- `src/models.py` - baseline, ridge, HGB, hybrid model
- `src/train.py` - validation, model selection, final fit, predictions

## Validation design
Train is Jan-Oct 2025; the 12,000 scored loads are Nov-Dec 2025, so random K-fold would leak (rows from the same day sit in both
sides) and overstate accuracy. I use **rolling-origin time validation**: train on data strictly before the window, validate on
Jul-Aug, then Sep-Oct. A **cold-start check** holds out all loads for 8 cities (validation contains 8 cities never seen in train,
touching ~12% of loads).

## Data issues and handling
| Issue | Handling |
|---|---|
| 1.41% of labels (677 / 48,000) are glitches: actual rate is x0.17-0.44 or x2.25-5.23 of the normal rate. Evidence: `src/label_noise.py` | Robust losses (Huber / absolute error); `MAE_clean` reported as a diagnostic |
| Negative weights (292 train / 145 val; sign flip, e.g. -47,500) | `abs()` + flag |
| Missing weight (300 / 165) | Median fill + flag |
| Missing `market_index` (374 / 249) | Filled with that day's mean + flag |
| Weight capped at 47,500 | Clipped |
| 8 validation cities unseen in train (12% of loads) | No city-ID features; location from lat/lon, distance, haversine/detour |
| `market_index` shift (train mean 1.08, val 0.93) | Log features + trailing windows |
| December chart rows lack `market_index`/`quote_signal` | Filled with the day's mean from `validation.csv` (unlabeled features only) |

## Results
**Time-based CV (mean of the two folds Jul-Aug, Sep-Oct; identical folds/features/target for every model)** - `outputs/catboost_comparison_summary.csv`

| Model | MAE | RMSE | MAPE % | MedAPE % | MAE_clean |
|---|---|---|---|---|---|
| **Hybrid (Huber + HGB-L1)** | **102.67** | 627.95 | **4.49** | **1.89** | **50.73** |
| Hybrid backbone + CatBoost-MAE | 110.53 | 628.57 | 5.09 | 1.96 | 58.78 |
| CatBoost-MAE | 115.51 | 630.46 | 5.22 | 2.18 | 63.77 |
| HGB-L1 | 118.03 | 630.36 | 5.01 | 2.00 | 66.41 |
| CatBoost-RMSE | 141.49 | 648.13 | 5.95 | 2.66 | 90.11 |
(Baseline median-$/mile: MAE 140.66, MedAPE 3.42.) RMSE is ~630 for every model because it is dominated by the glitch labels.
Only two folds exist, and the fold-to-fold MAE gap is large (hybrid 92 vs 113), so differences of ~$5-10 between close models are not conclusive;
the hybrid is kept because it is best on average, simplest to explain, and CatBoost gave no gain.

**Cold start** (`src/cold_start.py`: 5 seeds x 8 disjoint city groups x 2 time folds = 80 evaluations per model; train excludes every load touching the group):
hybrid MAE $103.26 cold vs $102.41 warm on identical rows (penalty +0.8%), MedAPE 1.92% vs 1.89%; HGB-L1 118.03 vs 117.97; baseline 140.99 vs 140.50.
Unseen cities cost almost nothing because location enters through lat/lon, distance and geometry, not city identity. (A single 8-city split earlier
suggested the hybrid was weaker on unseen cities; repeated sampling shows that was seed noise.)

## About the label glitches, AUC and MAE_clean (`src/label_noise.py`, output in `outputs/label_noise_report.txt`)
- Out-of-fold residuals (actual/predicted) of the final model are tightly clustered (5%-95%: 0.973-1.028) with a separate population in the tails. The share of rows beyond a given |log-ratio| is **1.41% for every threshold from 0.10 to 0.60** (0.71% up, 0.70% down), i.e. a distinct group, not a smooth tail. The rate is stable across months (1.3-1.7%) and equipment (1.35-1.51%).
- Predicting "is a glitch" from the features gives **AUC 0.502** (3 repeated 5-fold runs: 0.515/0.502/0.489; shuffled-label baseline 0.492), i.e. no signal. One weak exception: negative-weight rows show 3.1% vs 1.4% (n=292).
- Glitch rows account for **50-57% of the total MAE**, which is why mean error is far larger than median error (MedAPE 1.9%).
- `MAE_clean` = MAE on loads with $1.2 < rate/mile < $5 (98.6% of rows). Limitations: it filters on the **label**, so it is a diagnostic, not an achievable score; Spotter's metric will include whatever glitches their labels contain. The $/mile band catches 96.3% of the residual-defined glitches, leaves 25 inside (0.05% of rows), and excludes no non-glitch rows; a residual-based exclusion gives nearly the same MAE (40.1/57.2 vs 41.0/60.5 on the two folds). "Random" is inferred from AUC ~0.5 and flat rates by month/equipment, not from knowledge of how the data was generated.

## Limitations
No Nov/Dec labels exist, so holiday effects cannot be learned; the model carries forward the latest level with a weekday pattern.
Two time folds give a noisy estimate of future accuracy. If Spotter's metric is RMSE-like, glitch rows dominate it for every model.

## Reproducing the assessment

The original assessment datasets are not included in this public repository.
To run the training, scoring, and verification scripts, place the assessment-provided CSV files in the \data/\ directory using the filenames referenced by the scripts.

The final prediction file and December chart are included as assessment outputs.
