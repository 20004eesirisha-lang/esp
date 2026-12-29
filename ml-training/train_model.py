"""
Standalone ML Dataset Generator & Random Forest Trainer
Folder: ml-training/ (completely separate from backend/ and frontend/)

Generates:
  1. iiot_sensor_dataset.xlsx  - 1,200-row IIoT sensor & Edge-IIoTset dataset
  2. random_forest_model.pkl   - Trained RandomForestClassifier model
  3. iiot_ml_results.xlsx      - Model accuracy, classification report, feature importances & test predictions
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_XLSX = os.path.join(OUT_DIR, "iiot_sensor_dataset.xlsx")
RESULTS_XLSX = os.path.join(OUT_DIR, "iiot_ml_results.xlsx")
MODEL_PATH = os.path.join(OUT_DIR, "random_forest_model.pkl")

FEATURE_COLS = [
    "flame_detected",
    "vibration_detected",
    "vibration_pulses",
    "vibration_level_pct",
    "current_amps",
    "voltage_v",
    "packet_rate_pps",
]


def generate_dataset(n_per_class: int = 200, seed: int = 42) -> pd.DataFrame:
    """Create a balanced synthetic dataset aligned with the ESP32 + Edge-IIoTset telemetry."""
    rng = np.random.default_rng(seed)
    rows = []

    for _ in range(n_per_class):
        # 1. Normal (Idle: 0.0 A, 11.80 V, no flame, no vibration)
        rows.append({
            "flame_detected": 0,
            "vibration_detected": 0,
            "vibration_pulses": int(rng.integers(0, 2)),
            "vibration_level_pct": round(float(rng.uniform(0.0, 2.5)), 1),
            "current_amps": 0.0,
            "voltage_v": 11.80,
            "packet_rate_pps": int(rng.integers(32, 58)),
            "health_score": round(float(rng.uniform(95.0, 100.0)), 1),
            "fault_label": "Normal",
        })

        # 2. Vibration_Warning (SW-420 active: mid current 2.80 A, 11.50 V)
        pulses_w = int(rng.integers(15, 39))
        rows.append({
            "flame_detected": 0,
            "vibration_detected": 1,
            "vibration_pulses": pulses_w,
            "vibration_level_pct": round(min(100.0, (pulses_w / 40.0) * 100.0), 1),
            "current_amps": 2.80,
            "voltage_v": 11.50,
            "packet_rate_pps": int(rng.integers(38, 65)),
            "health_score": round(float(rng.uniform(62.0, 82.0)), 1),
            "fault_label": "Vibration_Warning",
        })

        # 3. Vibration_Critical (SW-420 >= 40 pps: mid/high current, 11.50 V)
        pulses_c = int(rng.integers(40, 75))
        rows.append({
            "flame_detected": 0,
            "vibration_detected": 1,
            "vibration_pulses": pulses_c,
            "vibration_level_pct": 100.0,
            "current_amps": round(float(rng.choice([2.80, 3.85])), 2),
            "voltage_v": 11.50,
            "packet_rate_pps": int(rng.integers(40, 72)),
            "health_score": round(float(rng.uniform(25.0, 52.0)), 1),
            "fault_label": "Vibration_Critical",
        })

        # 4. Flame_Alert (GPIO 27 active LOW -> Fire detected)
        vib_on = int(rng.integers(0, 2))
        rows.append({
            "flame_detected": 1,
            "vibration_detected": vib_on,
            "vibration_pulses": int(rng.integers(5, 30)) if vib_on else 0,
            "vibration_level_pct": round(float(rng.uniform(12.0, 75.0)), 1) if vib_on else 0.0,
            "current_amps": 2.80 if vib_on else 0.0,
            "voltage_v": 11.50 if vib_on else 11.80,
            "packet_rate_pps": int(rng.integers(40, 80)),
            "health_score": round(float(rng.uniform(10.0, 35.0)), 1),
            "fault_label": "Flame_Alert",
        })

        # 5. Cyber_DDoS (Edge-IIoTset high packet flood)
        rows.append({
            "flame_detected": 0,
            "vibration_detected": 0,
            "vibration_pulses": int(rng.integers(0, 3)),
            "vibration_level_pct": round(float(rng.uniform(0.0, 5.0)), 1),
            "current_amps": 0.0,
            "voltage_v": 11.80,
            "packet_rate_pps": int(rng.integers(15000, 95000)),
            "health_score": round(float(rng.uniform(85.0, 98.0)), 1),
            "fault_label": "Cyber_DDoS",
        })

        # 6. Cyber_MITM (Edge-IIoTset ARP spoofing / anomalous flow)
        rows.append({
            "flame_detected": 0,
            "vibration_detected": 0,
            "vibration_pulses": int(rng.integers(0, 3)),
            "vibration_level_pct": round(float(rng.uniform(0.0, 5.0)), 1),
            "current_amps": 0.0,
            "voltage_v": 11.80,
            "packet_rate_pps": int(rng.integers(160, 480)),
            "health_score": round(float(rng.uniform(85.0, 98.0)), 1),
            "fault_label": "Cyber_MITM",
        })

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.insert(0, "sample_id", range(1, len(df) + 1))
    return df


def main():
    df = generate_dataset(n_per_class=200, seed=42)

    # Save dataset to Excel
    summary_df = (
        df.groupby("fault_label")
        .agg(
            count=("sample_id", "count"),
            avg_vib_pulses=("vibration_pulses", "mean"),
            avg_current_amps=("current_amps", "mean"),
            avg_voltage_v=("voltage_v", "mean"),
            avg_packet_rate=("packet_rate_pps", "mean"),
            avg_health=("health_score", "mean"),
        )
        .round(2)
        .reset_index()
    )
    with pd.ExcelWriter(DATASET_XLSX, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Dataset", index=False)
        summary_df.to_excel(writer, sheet_name="Class_Summary", index=False)
    print(f"[DATASET] Saved {len(df)} rows to {DATASET_XLSX}")

    # Train Random Forest Classifier
    X = df[FEATURE_COLS]
    y = df["fault_label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"[MODEL] Random Forest Test Accuracy: {acc * 100:.2f}%")

    joblib.dump(model, MODEL_PATH)
    print(f"[MODEL] Saved trained model to {MODEL_PATH}")

    # Export evaluation results & predictions to Excel
    report_dict = classification_report(y_test, y_pred, output_dict=True)
    report_df = pd.DataFrame(report_dict).transpose().round(4).reset_index()
    report_df.rename(columns={"index": "metric_or_class"}, inplace=True)

    feat_imp_df = pd.DataFrame({
        "feature": FEATURE_COLS,
        "importance": np.round(model.feature_importances_, 4),
    }).sort_values("importance", ascending=False)

    preds_df = X_test.copy()
    preds_df["actual_label"] = y_test.values
    preds_df["predicted_label"] = y_pred
    preds_df["correct"] = preds_df["actual_label"] == preds_df["predicted_label"]

    with pd.ExcelWriter(RESULTS_XLSX, engine="openpyxl") as writer:
        report_df.to_excel(writer, sheet_name="Classification_Report", index=False)
        feat_imp_df.to_excel(writer, sheet_name="Feature_Importances", index=False)
        preds_df.to_excel(writer, sheet_name="Test_Predictions", index=False)
    print(f"[RESULTS] Saved evaluation & predictions to {RESULTS_XLSX}")


if __name__ == "__main__":
    main()
