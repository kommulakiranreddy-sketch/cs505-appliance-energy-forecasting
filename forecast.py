"""Make one next-hour forecast from the latest timestamp in a UCI-format CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from experiment import EXCLUDE, HERE, HORIZON, LOOKBACK, OUT, SEQ_FIELDS, load_csv, tabular_feature, tf


def forecast(data_path: Path, results_dir: Path = OUT) -> dict:
    dates, numeric, fields = load_csv(data_path)
    if len(dates) < LOOKBACK:
        raise ValueError(f"At least {LOOKBACK} rows are required")
    metadata = json.loads((results_dir / "metrics.json").read_text(encoding="utf-8"))
    t = len(dates) - 1
    winner = metadata["winner"]
    if winner == "Last-hour persistence":
        prediction = numeric["Appliances"][t - HORIZON + 1:t + 1].sum()
    elif winner in {"Ridge", "Ridge (energy + calendar)", "Gradient boosting"}:
        sensor_fields = [field for field in fields if field not in EXCLUDE]
        expected = metadata["sensor_fields"]
        if sensor_fields != expected:
            raise ValueError("CSV sensor columns differ from the training data")
        vector = tabular_feature(dates, numeric, sensor_fields, t).reshape(1, -1)
        files = {"Ridge": "ridge.joblib", "Ridge (energy + calendar)": "ridge_energy_calendar.joblib",
                 "Gradient boosting": "boosting.joblib"}
        if winner == "Ridge (energy + calendar)":
            vector = np.concatenate((vector[:, :LOOKBACK + 4], vector[:, -4:]), axis=1)
        file = files[winner]
        prediction = joblib.load(results_dir / file).predict(vector)[0]
    elif winner == "CNN-LSTM":
        seq = np.stack([numeric[field][t - LOOKBACK + 1:t + 1] for field in SEQ_FIELDS], axis=1)
        with np.load(results_dir / "sequence_scaling.npz") as scaling:
            scaled = ((seq - scaling["mean"]) / scaling["sd"]).astype(np.float32)
            raw = tf.keras.models.load_model(results_dir / "cnn_lstm.keras").predict(scaled[None, ...], verbose=0)[0, 0]
            prediction = raw * float(scaling["y_sd"]) + float(scaling["y_mean"])
    else:
        raise ValueError(f"Unknown saved winner: {winner}")
    return {
        "as_of": dates[t].isoformat(sep=" "),
        "model": winner,
        "forecast_next_hour_wh": round(float(max(prediction, 0)), 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "energydata_complete.csv")
    parser.add_argument("--results", type=Path, default=OUT)
    args = parser.parse_args()
    print(json.dumps(forecast(args.data, args.results), indent=2))


if __name__ == "__main__":
    main()
