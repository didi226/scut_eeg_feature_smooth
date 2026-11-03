
from pathlib import Path
import numpy as np

path = Path(r"E:\data\feature_smooth_data\seed_vig")
files = {
    "Original": "original_data.npy",
    "LDS-EM": "smoth_data_lds_cd.npy",
    "NLDS-UKF": "smoth_data_Unlds_sigmoid2_cd.npy",
}

data = {
    name: np.load(path / file, mmap_mode="r").reshape(23, 885, 17, 25)
    for name, file in files.items()
}

# Exclude differences crossing 40-epoch segment boundaries.
keep = np.arange(1, 885) % 40 != 0

def temporal_variance(x):
    diff = np.diff(x, axis=1)[:, keep]
    return np.var(diff, axis=1)

ref = temporal_variance(data["Original"])

for name in ("LDS-EM", "NLDS-UKF"):
    var = temporal_variance(data[name])
    valid = ref > 1e-12
    reduction = 100 * (1 - var[valid] / ref[valid])
    mae = np.mean(np.abs(data[name] - data["Original"]))

    print(
        f"{name}: "
        f"Median variance reduction = {np.median(reduction):.2f}%, "
        f"Mean variance reduction = {np.mean(reduction):.2f}%, "
        f"MAE = {mae:.6f}"
    )
