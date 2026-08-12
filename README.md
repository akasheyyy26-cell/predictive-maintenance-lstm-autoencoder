# Predictive Maintenance — LSTM Autoencoder Anomaly Detection

Unsupervised anomaly detection for industrial equipment using vibration sensor data. An LSTM Autoencoder is trained **only on normal (healthy) data**. It learns to reconstruct normal patterns well; when fed abnormal data, reconstruction error spikes — that spike is the early-warning signal.

## How it works

1. **Preprocessing** (`src/preprocessing.py`) — scales the raw signal and slices it into overlapping fixed-length windows via a sliding window.
2. **Model** (`src/model.py`) — an LSTM Encoder compresses each window to a small latent vector; an LSTM Decoder reconstructs the full window from that vector.
3. **Training** (`src/train.py`) — trained to minimize reconstruction error, using ONLY normal-labeled windows.
4. **Evaluation** (`src/evaluate.py`) — computes reconstruction error on a held-out test set (mix of normal + anomalous), picks a threshold from the 99th percentile of normal training error, and reports Precision/Recall/F1 against ground truth.

## Quickstart

```bash
pip install -r requirements.txt

# 1. Generate placeholder data (swap for real CWRU/CMAPSS data — see below)
python data/generate_synthetic_data.py

# 2. Train
python src/train.py

# 3. Evaluate
python src/evaluate.py
```

## Results (on synthetic placeholder data)

| Metric | Value |
|---|---|
| Precision | 0.986 |
| Recall | 0.863 |
| F1-score | 0.920 |

See `reconstruction_error_plot.png` for the reconstruction-error visualization and `results.md` for the raw numbers.

**Note:** these numbers are from the bundled synthetic data generator, used to validate the pipeline works end-to-end. Swap in a real dataset (see below) before citing results as a real project outcome.

## Using a real dataset

This pipeline is dataset-agnostic — it just needs a DataFrame with `signal` and `label` columns. To use a real benchmark:

- **CWRU Bearing Dataset**: https://engineering.case.edu/bearingdatacenter — download `.mat` files, load with `scipy.io.loadmat`, extract the vibration channel into a `signal` column.
- **NASA CMAPSS**: space-separated `.txt` files, load with `pandas.read_csv(sep=' ')`.

Replace the call to `generate_synthetic_vibration_data()` in `src/train.py` with your real loader — everything downstream (preprocessing, model, training, evaluation) works unchanged.

## Project structure

```
predictive-maintenance/
├── data/
│   └── generate_synthetic_data.py
├── src/
│   ├── preprocessing.py
│   ├── model.py
│   ├── train.py
│   └── evaluate.py
├── requirements.txt
└── README.md
```
