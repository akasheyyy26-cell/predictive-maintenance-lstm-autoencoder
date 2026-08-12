"""
PLACEHOLDER DATA GENERATOR.

This generates synthetic vibration-like sensor signals so the full pipeline
(preprocessing -> training -> evaluation) can be run and tested end-to-end
immediately, without first downloading a real dataset.

For a real project, replace this with a loader for:
  - CWRU Bearing Dataset: https://engineering.case.edu/bearingdatacenter
    (.mat files, load with scipy.io.loadmat)
  - NASA CMAPSS: https://www.nasa.gov/intelligent-systems-division/
    (space-separated .txt files, load with pandas.read_csv(sep=' '))

DO NOT present results from this synthetic data as real project results —
it exists only to validate that the code works.
"""

import numpy as np
import pandas as pd


def generate_synthetic_vibration_data(
    n_normal_samples: int = 4000,
    n_anomalous_samples: int = 400,
    sampling_points_per_sample: int = 1,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generates a synthetic time series representing a vibration sensor signal.

    Normal operation: a stable sine-wave-like signal with small random noise.
    Anomalous operation: the same base signal but with added irregular spikes
    and increased noise, simulating a bearing/component starting to fail.

    Returns a DataFrame with columns: ['signal', 'label'] where label=0 is
    normal and label=1 is anomalous (label is only used for EVALUATION, never
    given to the model during training).
    """
    rng = np.random.default_rng(seed)

    t_normal = np.arange(n_normal_samples)
    normal_signal = (
        np.sin(0.05 * t_normal)
        + 0.5 * np.sin(0.13 * t_normal)
        + rng.normal(0, 0.05, size=n_normal_samples)
    )

    t_anom = np.arange(n_anomalous_samples)
    base_anom = (
        np.sin(0.05 * t_anom)
        + 0.5 * np.sin(0.13 * t_anom)
        + rng.normal(0, 0.05, size=n_anomalous_samples)
    )
    # inject irregular spikes + growing noise to simulate degrading equipment
    spike_mask = rng.random(n_anomalous_samples) < 0.08
    spikes = np.where(spike_mask, rng.normal(0, 1.5, size=n_anomalous_samples), 0.0)
    growing_noise = np.linspace(0, 0.6, n_anomalous_samples) * rng.normal(0, 1, size=n_anomalous_samples)
    anomalous_signal = base_anom + spikes + growing_noise

    df = pd.DataFrame({
        "signal": np.concatenate([normal_signal, anomalous_signal]),
        "label": np.concatenate([
            np.zeros(n_normal_samples, dtype=int),
            np.ones(n_anomalous_samples, dtype=int),
        ]),
    })
    return df


if __name__ == "__main__":
    df = generate_synthetic_vibration_data()
    df.to_csv("synthetic_vibration_data.csv", index=False)
    print(f"Generated {len(df)} samples "
          f"({(df['label'] == 0).sum()} normal, {(df['label'] == 1).sum()} anomalous)")
    print("Saved to synthetic_vibration_data.csv")
