
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from intra_sub_test import within_subject_group_cv, leave_one_subject_out_cv


BASE = Path(r"E:\data\feature_smooth_data\seed_vig")
DATA_PATH = BASE / "SEED-VIG" / "pre_process_cd"
LABELS = np.load(BASE / "labels-numpy_data.npy").reshape(23, 885)


def classify_features(name, save_path, rewrite=False):
    """Classify smoothed features using SVM with fold-wise standardization."""
    file = save_path / f"{name}_SVM_scaled_group.npz"

    if file.exists() and not rewrite:
        with np.load(file) as result:
            intra, inter = result["intra"], result["inter"]
    else:
        data = np.load(DATA_PATH / f"{name}.npy").reshape(23, 885, 17, 25)
        clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", decision_function_shape="ovo"))

        intra, _ = within_subject_group_cv(data, LABELS, clf)
        inter, _ = leave_one_subject_out_cv(data, LABELS, clf)

        intra, inter = np.asarray(intra), np.asarray(inter)
        np.savez(file, intra=intra, inter=inter)

    print(f"{name}: Intra {intra.mean()*100:.2f} ± {intra.std()*100:.2f}% | "
          f"Inter {inter.mean()*100:.2f} ± {inter.std()*100:.2f}%")

    return {
        "intra_mean": intra.mean() * 100,
        "intra_std": intra.std() * 100,
        "inter_mean": inter.mean() * 100,
        "inter_std": inter.std() * 100
    }


def classify_alpha_beta(rewrite=False):
    """Parameter sensitivity analysis for alpha and beta."""
    save_path = DATA_PATH / "alpha_beta_results"
    save_path.mkdir(parents=True, exist_ok=True)
    results = []

    for alpha in [0.1, 0.5, 1, 10]:
        for beta in [0.1, 0.5, 1, 10]:
            name = f"NLDS_UKF_alpha_{alpha}_beta_{beta}"
            scores = classify_features(name, save_path, rewrite)
            results.append({"alpha": alpha, "beta": beta, **scores})
            pd.DataFrame(results).to_csv(save_path / "alpha_beta_scaled_results.csv", index=False)

    df = pd.DataFrame(results)
    table = pd.DataFrame({
        "alpha": df.alpha,
        "beta": df.beta,
        "Intra-subject (%)": [f"{m:.2f} ± {s:.2f}" for m, s in zip(df.intra_mean, df.intra_std)],
        "Inter-subject (%)": [f"{m:.2f} ± {s:.2f}" for m, s in zip(df.inter_mean, df.inter_std)]
    })

    table.to_csv(save_path / "Table3_scaled.csv", index=False, encoding="utf-8-sig")
    print("\n========== TABLE 3 ==========")
    print(table.to_string(index=False))
    return df


def classify_window(rewrite=False):
    """Window-size sensitivity analysis."""
    save_path = DATA_PATH / "window_classification"
    save_path.mkdir(parents=True, exist_ok=True)
    results = []

    for window in [5, 10, 20, 40]:
        name = f"NLDS_UKF_window_{window}"
        scores = classify_features(name, save_path, rewrite)
        results.append({"window": window, **scores})
        pd.DataFrame(results).to_csv(save_path / "window_scaled_results.csv", index=False)

    df = pd.DataFrame(results)
    table = pd.DataFrame({
        "Window": df.window,
        "Intra-subject (%)": [f"{m:.2f} ± {s:.2f}" for m, s in zip(df.intra_mean, df.intra_std)],
        "Inter-subject (%)": [f"{m:.2f} ± {s:.2f}" for m, s in zip(df.inter_mean, df.inter_std)]
    })

    table.to_csv(save_path / "window_scaled_summary.csv", index=False, encoding="utf-8-sig")
    print("\n========== WINDOW SIZE RESULTS ==========")
    print(table.to_string(index=False))
    return df


from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_window_size_results():
    """Plot Figure 6: effect of window size on classification accuracy."""
    base_path = Path(r"E:\data\feature_smooth_data\seed_vig")
    save_path = base_path / "SEED-VIG" / "pre_process_cd" / "window_classification"
    df = pd.read_csv(save_path / "window_scaled_results.csv").sort_values("window")

    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "svg.fonttype": "none"
    })

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.27, top=0.86, wspace=0.35)

    for i, (ax, setting) in enumerate(zip(axes, ["intra", "inter"])):
        ax.errorbar(
            df["window"], df[f"{setting}_mean"], yerr=df[f"{setting}_std"],
            fmt="-o" if i == 0 else "-s",
            color="#1f77b4", lw=1.6, ms=5, capsize=3
        )

        ax.set_title("Intra-Subject" if i == 0 else "Inter-Subject", pad=8)
        ax.set_xlabel("Window Size")
        ax.set_ylabel("Accuracy (%)")
        ax.set_xticks([5, 10, 20, 40])
        ax.set_ylim(0, 100 if i == 0 else 70)
        ax.grid(True, linestyle="--", alpha=0.4)

        ax.text(0.5, -0.34, f"({chr(97 + i)})",
                transform=ax.transAxes, ha="center", va="top", fontsize=12)

    fig.savefig(save_path / "Figure6_window_size.svg", format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path / 'Figure6_window_size.svg'}")


if __name__ == "__main__":
    plot_window_size_results()

# if __name__ == "__main__":
#     # alpha_beta_results = classify_alpha_beta(rewrite=False)
#     # window_results = classify_window(rewrite=False)
#     plot_window_size_results
