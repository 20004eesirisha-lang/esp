# Standalone ML Training & Excel Dataset (`ml-training/`)

This folder is completely separate from `backend/`, `frontend/`, and `iot-hardware/`.

## Contents
- `train_model.py` — Generates the 1,200-row IIoT sensor & Edge-IIoTset dataset, trains a `RandomForestClassifier`, saves the model, and exports evaluation results to Excel.
- `iiot_sensor_dataset.xlsx` — Excel workbook with `Dataset` (1,200 samples) and `Class_Summary` sheets.
- `random_forest_model.pkl` — Trained `scikit-learn` Random Forest model (`joblib`).
- `iiot_ml_results.xlsx` — Excel workbook with `Classification_Report`, `Feature_Importances`, and `Test_Predictions`.

## Run Training
```bash
python ml-training/train_model.py
```
