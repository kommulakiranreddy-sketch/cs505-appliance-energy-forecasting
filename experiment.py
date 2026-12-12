"""Forecast appliance energy for the next hour from past and current readings."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from datetime import datetime, timedelta
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
SEED = 42
LOOKBACK = 12  # two hours of ten-minute readings
HORIZON = 6    # next six ten-minute readings = next hour
SEQ_FIELDS = ("Appliances", "lights", "T1", "RH_1", "T6", "RH_6")
AIRPORT_FIELDS = {"T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint"}
EXCLUDE = {"date", "Appliances", "rv1", "rv2"} | AIRPORT_FIELDS


def load_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        fields = reader.fieldnames
    if not rows or not fields or "Appliances" not in fields or "date" not in fields:
        raise ValueError("Expected the UCI energydata_complete.csv schema")
    dates = np.array([datetime.fromisoformat(row["date"]) for row in rows])
    numeric = {field: np.array([float(row[field]) for row in rows], dtype=np.float64)
               for field in fields if field != "date"}
    if not all(np.isfinite(values).all() for values in numeric.values()):
        raise ValueError("Dataset contains missing or non-finite numeric values")
    if not all(dates[i + 1] - dates[i] == timedelta(minutes=10) for i in range(len(dates) - 1)):
        raise ValueError("Expected uninterrupted ten-minute time steps")
    return dates, numeric, fields


def build_examples(dates, numeric, fields):
    appliance = numeric["Appliances"]
    sensor_fields = [field for field in fields if field not in EXCLUDE]
    tabular, sequences, targets, current_times, last_hour = [], [], [], [], []
    indices = np.arange(LOOKBACK - 1, len(dates) - HORIZON)
    for t in indices:
        past = appliance[t - LOOKBACK + 1:t + 1]
        tabular.append(tabular_feature(dates, numeric, sensor_fields, t))
        sequences.append(np.stack([numeric[field][t - LOOKBACK + 1:t + 1] for field in SEQ_FIELDS], axis=1))
        targets.append(float(appliance[t + 1:t + HORIZON + 1].sum()))
        last_hour.append(float(past[-HORIZON:].sum()))
        current_times.append(dates[t])
    return (indices, np.asarray(tabular, dtype=np.float32),
            np.asarray(sequences, dtype=np.float32), np.asarray(targets, dtype=np.float32),
            np.asarray(current_times), np.asarray(last_hour, dtype=np.float32), sensor_fields)


def tabular_feature(dates, numeric, sensor_fields, t):
    """Build one feature row from data available at prediction time t."""
    past = numeric["Appliances"][t - LOOKBACK + 1:t + 1]
    clock = dates[t]
    hour = clock.hour + clock.minute / 60
    weekday = clock.weekday()
    calendar = [
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * weekday / 7), np.cos(2 * np.pi * weekday / 7),
    ]
    return np.asarray(
        list(past[::-1])
        + [float(past[-3:].mean()), float(past[-6:].mean()), float(past.mean()),
           float(past[-6:].std())]
        + [numeric[field][t] for field in sensor_fields]
        + calendar, dtype=np.float32,
    )


def split_indices(indices, n_rows):
    train_end = int(0.70 * n_rows)
    val_end = int(0.85 * n_rows)
    # Purge forecast windows across boundaries. Historical inputs may cross a boundary
    # because those past readings would be known at the prediction timestamp.
    train = np.flatnonzero(indices + HORIZON < train_end)
    validation = np.flatnonzero((indices >= train_end) & (indices + HORIZON < val_end))
    test = np.flatnonzero(indices >= val_end)
    return {"train": train, "validation": validation, "test": test}, (train_end, val_end)


def score(y_true, prediction):
    prediction = np.maximum(np.asarray(prediction).reshape(-1), 0)
    return {
        "mae_wh": round(float(mean_absolute_error(y_true, prediction)), 2),
        "rmse_wh": round(float(np.sqrt(mean_squared_error(y_true, prediction))), 2),
        "r2": round(float(r2_score(y_true, prediction)), 4),
        "n": int(len(y_true)),
    }


def cnn_lstm(n_features):
    model = tf.keras.Sequential([
        tf.keras.layers.Input((LOOKBACK, n_features)),
        tf.keras.layers.Conv1D(32, 3, activation="relu", padding="causal"),
        tf.keras.layers.LSTM(32),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss="mse", metrics=["mae"])
    return model


def block_bootstrap_interval(errors, dates, n_resamples=2000):
    rng = np.random.default_rng(SEED)
    days = np.array([d.date().isoformat() for d in dates])
    unique_days = np.unique(days)
    blocks = [np.flatnonzero(days == day) for day in unique_days]
    values = []
    for _ in range(n_resamples):
        chosen = rng.integers(0, len(blocks), size=len(blocks))
        sampled = np.concatenate([blocks[i] for i in chosen])
        values.append(np.mean(errors[sampled]))
    return [round(float(v), 2) for v in np.quantile(values, [0.025, 0.975])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "energydata_complete.csv")
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    OUT.mkdir(exist_ok=True)
    tf.keras.utils.set_random_seed(SEED)
    dates, numeric, fields = load_csv(args.data)
    (indices, tabular, sequences, targets, current_times, last_hour, sensor_fields) = build_examples(dates, numeric, fields)
    splits, boundaries = split_indices(indices, len(dates))
    train, val, test = (splits[name] for name in ("train", "validation", "test"))

    models = {}
    validation_predictions = {"Last-hour persistence": last_hour[val]}
    test_predictions = {"Last-hour persistence": last_hour[test]}

    # Same preprocessing and parameter grid with and without home sensors.
    energy_calendar = np.concatenate((tabular[:, :LOOKBACK + 4], tabular[:, -4:]), axis=1)
    ridge_results = {}
    for name, features, filename in (
        ("Ridge (energy + calendar)", energy_calendar, "ridge_energy_calendar.joblib"),
        ("Ridge", tabular, "ridge.joblib"),
    ):
        trials = {}
        best_model = None
        best_mae = float("inf")
        for alpha in (1.0, 100.0, 1000.0):
            model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            model.fit(features[train], targets[train])
            prediction = np.maximum(model.predict(features[val]), 0)
            mae = float(mean_absolute_error(targets[val], prediction))
            trials[str(alpha)] = mae
            if mae < best_mae:
                best_mae, best_model = mae, model
                validation_predictions[name] = prediction
        models[name] = best_model
        test_predictions[name] = np.maximum(best_model.predict(features[test]), 0)
        joblib.dump(best_model, OUT / filename)
        ridge_results[name] = {"validation_grid_mae": trials, "selected_alpha": best_model[-1].alpha}

    boosting_trials = {}
    for leaves in (15, 31):
        for rate in (0.05, 0.1):
            model = HistGradientBoostingRegressor(max_iter=200, max_leaf_nodes=leaves,
                                                  learning_rate=rate, early_stopping=False, random_state=SEED)
            model.fit(tabular[train], targets[train])
            name = f"leaves={leaves},rate={rate}"
            boosting_trials[name] = float(mean_absolute_error(targets[val], np.maximum(model.predict(tabular[val]), 0)))
    best_boost = min(boosting_trials, key=boosting_trials.get)
    parts = dict(part.split("=") for part in best_boost.split(","))
    models["Gradient boosting"] = HistGradientBoostingRegressor(
        max_iter=200, max_leaf_nodes=int(parts["leaves"]),
        learning_rate=float(parts["rate"]), early_stopping=False, random_state=SEED,
    )
    models["Gradient boosting"].fit(tabular[train], targets[train])
    validation_predictions["Gradient boosting"] = np.maximum(models["Gradient boosting"].predict(tabular[val]), 0)
    test_predictions["Gradient boosting"] = np.maximum(models["Gradient boosting"].predict(tabular[test]), 0)
    joblib.dump(models["Gradient boosting"], OUT / "boosting.joblib")

    # Sequence and target scaling are learned from training data only.
    seq_mean = sequences[train].mean(axis=(0, 1))
    seq_sd = sequences[train].std(axis=(0, 1))
    seq_sd[seq_sd < 1e-6] = 1
    y_mean, y_sd = float(targets[train].mean()), float(targets[train].std())
    scaled_seq = (sequences - seq_mean) / seq_sd
    scaled_y = (targets - y_mean) / y_sd
    model = cnn_lstm(len(SEQ_FIELDS))
    history = model.fit(
        scaled_seq[train], scaled_y[train], validation_data=(scaled_seq[val], scaled_y[val]),
        epochs=args.epochs, batch_size=64, shuffle=False, verbose=2,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)],
    )
    model.save(OUT / "cnn_lstm.keras")
    np.savez(OUT / "sequence_scaling.npz", mean=seq_mean, sd=seq_sd, y_mean=y_mean, y_sd=y_sd)
    validation_predictions["CNN-LSTM"] = np.maximum(model.predict(scaled_seq[val], verbose=0).reshape(-1) * y_sd + y_mean, 0)
    test_predictions["CNN-LSTM"] = np.maximum(model.predict(scaled_seq[test], verbose=0).reshape(-1) * y_sd + y_mean, 0)

    val_scores = {name: score(targets[val], pred) for name, pred in validation_predictions.items()}
    # The selection decision does not use test outcomes.
    winner = min(validation_predictions, key=lambda name: mean_absolute_error(targets[val], validation_predictions[name]))
    test_scores = {name: score(targets[test], pred) for name, pred in test_predictions.items()}
    threshold = float(np.quantile(targets[train], 0.75))
    peak_mask = targets[test] >= threshold
    peak_scores = {name: score(targets[test][peak_mask], pred[peak_mask]) for name, pred in test_predictions.items()}
    winner_pred = test_predictions[winner]
    errors = np.abs(targets[test] - winner_pred)
    baseline_errors = np.abs(targets[test] - test_predictions["Last-hour persistence"])
    ci = block_bootstrap_interval(errors, current_times[test])
    baseline_diff = block_bootstrap_interval(baseline_errors - errors, current_times[test])
    ridge_sensor_diff = block_bootstrap_interval(
        np.abs(targets[test] - test_predictions["Ridge (energy + calendar)"])
        - np.abs(targets[test] - test_predictions["Ridge"]), current_times[test],
    )

    result = {
        "question": "Can sensor history improve one-hour-ahead appliance energy forecasts over last-hour persistence?",
        "source": "UCI Appliances Energy Prediction, DOI 10.24432/C5VC8G",
        "source_csv_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "rows": len(dates),
        "first_timestamp": dates[0].isoformat(sep=" "),
        "last_timestamp": dates[-1].isoformat(sep=" "),
        "forecast_definition": "At time t, predict sum of Appliances Wh at t+1 through t+6 (next hour)",
        "lookback_steps": LOOKBACK,
        "horizon_steps": HORIZON,
        "excluded_columns": sorted(EXCLUDE - {"date", "Appliances"}),
        "sensor_fields": sensor_fields,
        "sequence_fields": list(SEQ_FIELDS),
        "split_boundaries": [dates[i].isoformat(sep=" ") for i in boundaries],
        "split_n": {name: len(idx) for name, idx in splits.items()},
        "split_time_ranges": {name: [current_times[idx[0]].isoformat(sep=" "), current_times[idx[-1]].isoformat(sep=" ")] for name, idx in splits.items()},
        "ridge_comparison": ridge_results,
        "boosting_validation_grid_mae": boosting_trials,
        "boosting_selected": best_boost,
        "lstm_history": {k: [float(x) for x in v] for k, v in history.history.items()},
        "selection_rule": "Lowest chronological validation MAE; test outcomes are not used for selection",
        "winner": winner,
        "validation_metrics": val_scores,
        "test_metrics": test_scores,
        "peak_threshold_wh": round(threshold, 2),
        "test_peak_metrics": peak_scores,
        "winner_test_mae_95pct_day_block_bootstrap_ci_wh": ci,
        "winner_vs_persistence_mae_savings_95pct_day_block_bootstrap_ci_wh": baseline_diff,
        "ridge_sensor_mae_savings_95pct_day_block_bootstrap_ci_wh": ridge_sensor_diff,
        "outdoor_temperature_mean_c_by_split": {
            name: round(float(numeric["T_out"][indices[idx]].mean()), 2) for name, idx in splits.items()
        },
        "versions": {"numpy": np.__version__, "tensorflow": tf.__version__, "sklearn": __import__("sklearn").__version__},
    }
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez(OUT / "test_predictions.npz", actual=targets[test], timestamps=current_times[test].astype("datetime64[s]"),
             **{name.lower().replace(" ", "_").replace("-", "_"): pred for name, pred in test_predictions.items()})

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    names = list(test_scores)
    display_names = names.copy()
    display_names[names.index("Ridge")] = "Ridge (with sensors)"
    values = [test_scores[name]["mae_wh"] for name in names]
    bars = ax.barh(display_names, values, color=["#a0aab4", "#527da5", "#358568", "#bd783e", "#695b88"])
    ax.set_xlim(0, max(values) * 1.2)
    ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.set_xlabel("Test mean absolute error (Wh; lower is better)")
    ax.invert_yaxis()
    fig.savefig(OUT / "model_comparison.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    show = min(288, len(test))
    ax.plot(current_times[test][:show], targets[test][:show], label="Actual next-hour total", linewidth=1.5)
    ax.plot(current_times[test][:show], winner_pred[:show], label=f"Forecast: {winner}", linewidth=1.2)
    ax.set_ylabel("Next-hour appliance energy (Wh)")
    ax.legend()
    fig.autofmt_xdate()
    fig.savefig(OUT / "forecast_window.png", dpi=200)
    plt.close(fig)
    print(json.dumps({"winner": winner, "validation_metrics": val_scores, "test_metrics": test_scores,
                      "test_peak_metrics": peak_scores, "winner_mae_ci": ci}, indent=2))


if __name__ == "__main__":
    main()
