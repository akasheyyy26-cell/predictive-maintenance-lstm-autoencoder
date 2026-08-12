# Project Prompt: Predictive Maintenance — LSTM Autoencoder Anomaly Detection

Use this as your starting prompt with an AI coding assistant, or as your own project spec.

---

## Project Goal

Build an unsupervised anomaly detection system for industrial equipment using vibration sensor data. An LSTM Autoencoder is trained ONLY on normal (healthy) operating data. It learns to reconstruct normal patterns well; when fed abnormal data, its reconstruction error spikes — that spike is the early-warning signal for equipment failure.

## Tech Stack

- Python 3.10+
- PyTorch
- NumPy / Pandas
- scikit-learn (metrics, scaling)
- Matplotlib (plots)

## Dataset

Designed to work with the **CWRU Bearing Dataset** (Case Western Reserve University) or **NASA CMAPSS** — both are standard, well-documented public benchmarks for this exact problem. This repo ships with a **synthetic data generator** so the full pipeline runs end-to-end immediately without needing to download anything first — swap in the real dataset by replacing `data/load_real_data.py`'s loader with one that reads the actual `.mat` (CWRU) or `.txt` (CMAPSS) files.

## Build in 4 Stages

### 1. Data Preprocessing (`src/preprocessing.py`)
- Normalize/scale raw sensor readings (StandardScaler, fit only on training/normal data)
- Sliding-window transform: convert a continuous signal into overlapping fixed-length sequences the LSTM can consume, shape `(num_windows, window_size, num_features)`
- Train/val/test split done in time order (never shuffle randomly for time-series — that leaks future into past)

### 2. Model (`src/model.py`)
- LSTM Encoder: compresses an input window down to a small latent vector
- LSTM Decoder: reconstructs the full window from that latent vector
- Trained end-to-end to minimize reconstruction error (MSE) on NORMAL data only

### 3. Training (`src/train.py`)
- Train only on windows labeled/assumed normal
- Track training/validation reconstruction loss per epoch
- Save the best checkpoint

### 4. Evaluation (`src/evaluate.py`)
- Compute reconstruction error for every window in the test set (mix of normal + anomalous)
- Pick a threshold (e.g. 95th/99th percentile of training reconstruction error)
- Flag windows above threshold as anomalies
- Report Precision, Recall, F1 against the (simulated or real) ground-truth labels
- Plot reconstruction error over time with the threshold line — this is the plot you show in an interview

## Deliverables

- `data/generate_synthetic_data.py` — placeholder data generator (clearly labeled as synthetic, for pipeline testing)
- `src/preprocessing.py` — scaling + sliding window
- `src/model.py` — LSTM Autoencoder
- `src/train.py` — training loop
- `src/evaluate.py` — thresholding + metrics + plots
- `README.md` — how to run each stage, how to swap in the real CWRU/CMAPSS dataset, and real results once trained

## Honesty Notes

- All numbers in the README must come from actually running the code
- Synthetic data is explicitly for pipeline validation — real interview/resume claims should be based on results from the real CWRU or CMAPSS dataset once you swap it in
- Status should stay "In Development" until trained and evaluated on real data
