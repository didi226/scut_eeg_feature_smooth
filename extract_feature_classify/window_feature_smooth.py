
from pathlib import Path
import numpy as np
from feature_smooth import feature_smooth


def calculate_window_features(rewrite=False):
    """Calculate NLDS-UKF features for different window sizes."""
    base_path = Path(r"E:\data\feature_smooth_data\seed_vig")
    save_path = base_path / "SEED-VIG" / "pre_process_cd"
    save_path.mkdir(parents=True, exist_ok=True)

    data = np.load(base_path / "original_data.npy").reshape(23, 885, 17, 25)

    for window in [5, 10, 20, 40]:
        file = save_path / f"NLDS_UKF_window_{window}.npy"

        if file.exists() and not rewrite:
            print(f"Skip: {file.name}")
            continue

        smoothed = np.concatenate([
            feature_smooth(subject, "NDS-UKF", window_size=window, alpha=1, beta=1)
            for subject in data
        ], axis=0)

        assert smoothed.shape == (20355, 17, 25), smoothed.shape
        np.save(file, smoothed)
        print(f"Saved: {file.name}, shape: {smoothed.shape}")


if __name__ == "__main__":
    calculate_window_features()
