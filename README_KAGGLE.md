# IGCC deep-learning → Kaggle package

## 1. Prepare on your local machine (repository root)

Copy `prepare_deep_learning_igcc.py` into `scripts/` and run:

```bash
python scripts/prepare_deep_learning_igcc.py \
  --input data/dataset_epidemiologic_igcc_v1.csv \
  --output data/deep_learning_igcc_kaggle
```

Default design:
- target: `igc_c_future_4w`
- country-week sequences, length 8
- train sample years: 2020–2023
- validation sample year: 2024
- test sample year: 2025
- 4-week purge before validation
- median imputation + StandardScaler fitted only on training-era predictor rows
- target scaling fitted only on `y_train` in Kaggle

The script writes `feature_audit.csv`. Inspect it before uploading. It excludes identifiers, target/target-validity fields, helper columns, and names containing future/ahead/next/lead/forecast/expected/outcome/label. For maximum methodological control, pass an explicit reviewed whitelist with `--features col1 col2 ...`.

## 2. Upload as a Kaggle Dataset (manual; no GitHub connection)

Create a folder/dataset containing these generated files:
- `sequences_igcc.npz`
- `sequence_metadata.csv`
- `metadata.json`
- `input_preprocessing.joblib`

Also upload these code files to the Kaggle notebook as notebook files or dataset files:
- `kaggle_train_igcc.py`
- `deep_models.py`

## 3. Run in Kaggle

```bash
!python kaggle_train_igcc.py --data /kaggle/input/igcc-deep-learning --output /kaggle/working/igcc_results
```

Download the output folder from `/kaggle/working/igcc_results`:
- `deep_learning_metrics.csv`
- `deep_mlp.pt`, `deep_gru.pt`, `deep_lstm.pt`, `deep_transformer.pt`
- per-model histories and test predictions
- `run_metadata.json`

## Methodological notes

The script evaluates samples by their `week_start` year. The 4-week purge removes the final training labels whose 4-week-ahead outcome could overlap the validation period. Validation controls early stopping; test is only used for final evaluation. Do not tune hyperparameters based on test results.

Transfer/few-shot is a later stage: first inspect whether the target-domain dataset has the same predictor names, order, temporal frequency, and target definition. The existing transfer code enforces exact feature compatibility; it cannot safely transfer weights across incompatible input dimensions.
