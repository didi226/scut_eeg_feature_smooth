from pathlib import Path
import numpy as np
from feature_smooth import feature_smooth

base_path = Path(r"E:\data\feature_smooth_data\seed_vig")
save_path = base_path / "SEED-VIG" / "pre_process_cd"
save_path.mkdir(parents=True, exist_ok=True)

data = np.load(base_path / "original_data.npy")
assert data.shape == (20355, 17, 25), data.shape
data = data.reshape(23, 885, 17, 25)

for alpha in [0.1, 0.5, 1, 10]:
    for beta in [0.1, 0.5, 1, 10]:
        file = save_path / f"NLDS_UKF_alpha_{alpha}_beta_{beta}.npy"
        if file.exists():
            print(f"Skip: {file.name}")
            continue

        smoothed = np.concatenate([
            feature_smooth(subject, "NDS-UKF", window_size=40, alpha=alpha, beta=beta)
            for subject in data
        ], axis=0)

        np.save(file, smoothed)
        print(f"Saved: {file.name}, shape: {smoothed.shape}")