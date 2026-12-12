# One-hour-ahead appliance energy forecasting

This project predicts the total appliance electricity use in the next hour from readings available now and during the preceding two hours. It uses the [UCI Appliances Energy Prediction dataset](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction) (Luis Candanedo, DOI [10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G), CC BY 4.0). The 10-minute data cover one low-energy house in Belgium from January to May 2016.

## Reproduce

Use Python 3.11 and a fresh virtual environment. From this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python experiment.py
```

The dataset is included at `data/energydata_complete.csv` so the experiment needs no network access. The original source ZIP is also in `data/` for provenance. The experiment writes models, scalers, metrics, predictions, and figures to `results/`.

After training, `python forecast.py --data path/to/updated_data.csv` forecasts from the final row of any CSV with the same schema and uninterrupted ten-minute readings. The output is the predicted total energy in Wh for the following six readings. Model files should only be loaded from trusted sources.

The code uses a chronological 70/15/15 partition with six readings purged before each boundary so forecast target windows do not overlap across partitions. It compares last-hour persistence, two ridge models, histogram gradient boosting, and a CNN-LSTM. Comparing ridge with and without home sensors isolates their contribution within that model family. Hyperparameters and early stopping use the validation period. The selected model is chosen by validation MAE and evaluated on the later test period. Results include high-consumption errors and paired bootstrap intervals that resample whole test days.

The model inputs exclude the two random `rv` columns and the six interpolated airport weather fields. Airport temperature is used only to describe how the evaluation periods differ. The project uses a fixed seed and disables TensorFlow oneDNN optimizations by default. Small numerical differences can still occur across computers. The study covers one home and a single test period.
