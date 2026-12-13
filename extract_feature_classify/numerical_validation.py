"""SEED-VIG numerical audit; preserves the uploaded feature_smooth.py model.
Run in the original Python environment. Only audit outputs are written.
"""
from pathlib import Path
from itertools import product
from collections import Counter
from importlib.metadata import version
import hashlib
import inspect
import json
import platform
import warnings

import numpy as np
import pandas as pd
from pykalman import UnscentedKalmanFilter
from pykalman.unscented import moments2points

BASE = Path(r"D:\data\feature_smooth_data\seed_vig")
DATA_PATH = BASE / "SEED-VIG" / "pre_process_cd"
SAVE_PATH = BASE / "numerical_validation"
WINDOW_SIZE = 40
N_JOBS = 4
RUN_GRID = False       # True: all 16 alpha/beta settings (Table 3)
RUN_LINEAR = True      # Matched linear model, default (1, 1) only
RTOL, ATOL = 1e-10, 1e-10   # Descriptive comparison, not a validity threshold


def update_stats(stats, stage, values, domain=False):
    """Accumulate scalar counts and finite ranges without keeping all sigma points."""
    x = np.asarray(values).ravel()
    finite = x[np.isfinite(x)]
    row = stats.setdefault(stage, dict(n=0, n_finite=0, n_nan=0, n_posinf=0,
                                      n_neginf=0, n_out_of_domain=0,
                                      minimum=np.inf, maximum=-np.inf, max_abs=0.0))
    row['n'] += x.size
    row['n_finite'] += finite.size
    row['n_nan'] += int(np.isnan(x).sum())
    row['n_posinf'] += int(np.isposinf(x).sum())
    row['n_neginf'] += int(np.isneginf(x).sum())
    if domain:
        row['n_out_of_domain'] += int((np.abs(finite) >= 1).sum())
    if finite.size:
        row['minimum'] = min(row['minimum'], float(finite.min()))
        row['maximum'] = max(row['maximum'], float(finite.max()))
        row['max_abs'] = max(row['max_abs'], float(np.abs(finite).max()))


def merge_stats(total, part):
    for stage, row in part.items():
        if stage not in total:
            total[stage] = row.copy()
            continue
        dst = total[stage]
        for key in ['n', 'n_finite', 'n_nan', 'n_posinf', 'n_neginf', 'n_out_of_domain']:
            dst[key] += row[key]
        dst['minimum'] = min(dst['minimum'], row['minimum'])
        dst['maximum'] = max(dst['maximum'], row['maximum'])
        dst['max_abs'] = max(dst['max_abs'], row['max_abs'])


def make_filter(measurement_function, initial_state_mean):
    return UnscentedKalmanFilter(observation_functions=measurement_function,
                                transition_covariance=0.1,
                                observation_covariance=0.001,
                                initial_state_mean=initial_state_mean,
                                initial_state_covariance=1)


def audit_subject(subject, subject_id, alpha, beta, window_size, run_linear):
    """Same per-feature/channel/window ordering as seed/feature_smooth.py."""
    stats, failures, counts, warning_counts = {}, [], Counter(), Counter()
    for model in (('original', 'linear') if run_linear else ('original',)):
        for key in ('attempted', 'returned', 'finite', 'exceptions'):
            counts[f'{model}_{key}'] = 0
    refined = np.full(subject.shape, np.nan)
    linear = np.full(subject.shape, np.nan) if run_linear else None
    gain = alpha * beta / 5
    update_stats(stats, 'raw_DE', subject)

    for i_feature in range(subject.shape[2]):
        for i_channel in range(subject.shape[1]):
            data = subject[:, i_channel, i_feature]
            trace = {k: [] for k in ['init_arg', 'init_output', 'initial_mean',
                                     'sigma_state', 'sigma_arg', 'sigma_output',
                                     'sigma_noisy_output', 'sigma_linear_residual',
                                     'smoothed_covariance']}

            def measurement_function(x, w):
                u = beta * x / (5 * 10 ** 7)
                y = alpha * np.arctanh(u) * 10 ** 7
                result = y + w
                trace['sigma_state'].append(np.asarray(x).item())
                trace['sigma_arg'].append(np.asarray(u).item())
                trace['sigma_output'].append(np.asarray(y).item())
                trace['sigma_noisy_output'].append(np.asarray(result).item())
                trace['sigma_linear_residual'].append(np.asarray(y - gain * x).item())
                return result

            def measurement_function_oly_x(x):
                u = beta * x / (5 * 10 ** 7)
                y = alpha * np.arctanh(u) * 10 ** 7
                trace['init_arg'].append(np.asarray(u).item())
                trace['init_output'].append(np.asarray(y).item())
                return y

            def linear_measurement(x, w):
                return gain * x + w

            for begin in range(0, len(data), window_size):
                end = min(begin + window_size, len(data))
                data_window = data[begin:end]
                context = dict(subject=subject_id, channel=i_channel, feature=i_feature,
                               start=begin, end_exclusive=end)
                counts['original_attempted'] += 1
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    try:
                        # Identical initialization to original code: NOT inverse mapping.
                        initial_state = [measurement_function_oly_x(x) for x in data_window]
                        initial_state_mean = np.mean(initial_state)
                        trace['initial_mean'].append(initial_state_mean)
                        kf = make_filter(measurement_function, initial_state_mean)
                        means, covs = kf.smooth(data_window)
                        refined[begin:end, i_channel, i_feature] = means.flatten()
                        trace['smoothed_covariance'].extend(covs.ravel())
                        counts['original_returned'] += 1
                        if np.isfinite(means).all() and np.isfinite(covs).all():
                            counts['original_finite'] += 1
                        else:
                            failures.append(dict(**context, model='original',
                                                 error='Nonfinite smoothed means or covariances'))
                    except Exception as exc:
                        # Audit-only handling: log and leave this window NaN. No repair.
                        counts['original_exceptions'] += 1
                        failures.append(dict(**context, model='original', error=repr(exc)))
                    else:
                        if run_linear:
                            counts['linear_attempted'] += 1
                            try:
                                # Change only observation mapping, retain exact original init.
                                lkf = make_filter(linear_measurement, initial_state_mean)
                                lm, lc = lkf.smooth(data_window)
                                linear[begin:end, i_channel, i_feature] = lm.flatten()
                                counts['linear_returned'] += 1
                                if np.isfinite(lm).all() and np.isfinite(lc).all():
                                    counts['linear_finite'] += 1
                                else:
                                    failures.append(dict(**context, model='linear',
                                                         error='Nonfinite means or covariances'))
                            except Exception as exc:
                                counts['linear_exceptions'] += 1
                                failures.append(dict(**context, model='linear', error=repr(exc)))
                warning_counts.update(f'{w.category.__name__}: {w.message}' for w in caught)

            for stage, values in trace.items():
                update_stats(stats, stage, values, domain=stage in ('init_arg', 'sigma_arg'))

    update_stats(stats, 'refined_output', refined)
    if run_linear:
        update_stats(stats, 'linear_refined_output', linear)
    print(f'Subject {subject_id:02d}: {counts["original_finite"]}/{counts["original_attempted"]} finite windows', flush=True)
    return refined, linear, stats, failures, counts, warning_counts


def compare_features(a, b, name):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    if a.shape != b.shape:
        raise ValueError(f'Inconsistent feature shapes: {a.shape}, {b.shape}')
    finite = np.isfinite(a) & np.isfinite(b)
    x, y = a[finite], b[finite]
    diff = np.abs(x - y)
    return dict(comparison=name, n_total=a.size, n_paired_finite=int(finite.sum()),
                n_nonfinite_a=int((~np.isfinite(a)).sum()), n_nonfinite_b=int((~np.isfinite(b)).sum()),
                n_exact=int((x == y).sum()), n_close=int(np.isclose(x, y, rtol=RTOL, atol=ATOL).sum()),
                rtol=RTOL, atol=ATOL, mae=float(diff.mean()) if diff.size else np.nan,
                rmse=float(np.sqrt(np.mean(diff**2))) if diff.size else np.nan,
                max_abs_error=float(diff.max()) if diff.size else np.nan)


def relative_nonlinearity(u):
    """Endpoint relative deviation atanh(u)/u - 1; stable at tiny u."""
    if not np.isfinite(u) or u >= 1:
        return np.nan
    if u < 1e-3:
        return u**2 / 3 + u**4 / 5 + u**6 / 7
    return np.arctanh(u) / u - 1


def run_validation(data, alpha=1, beta=1, window_size=40, run_linear=False):
    save_path = SAVE_PATH / f'alpha_{alpha}_beta_{beta}_window_{window_size}'
    save_path.mkdir(parents=True, exist_ok=True)
    if N_JOBS == 1:
        results = [audit_subject(s, i+1, alpha, beta, window_size, run_linear) for i, s in enumerate(data)]
    else:
        from joblib import Parallel, delayed, parallel_config
        with parallel_config(backend='loky', inner_max_num_threads=1):
            results = Parallel(n_jobs=N_JOBS, verbose=10)(delayed(audit_subject)(s, i+1, alpha, beta, window_size, run_linear)
                                                        for i, s in enumerate(data))
    stats, failures, counts, warning_counts = {}, [], Counter(), Counter()
    subject_rows = []
    for i, (_, _, part, errors, cnt, warn) in enumerate(results, 1):
        merge_stats(stats, part)
        failures.extend(errors)
        counts.update(cnt)
        warning_counts.update(warn)
        subject_rows.append(dict(subject=i, **cnt))
    rows = []
    for stage, row in stats.items():
        row = row.copy()
        domain = stage in ('init_arg', 'sigma_arg')
        if domain:
            row['n_invalid_argument'] = row['n_out_of_domain'] + row['n'] - row['n_finite']
            row['relative_nonlinearity_at_max_abs'] = relative_nonlinearity(row['max_abs']) if row['n_finite'] and not row['n_invalid_argument'] else np.nan
        else:
            row['n_out_of_domain'] = np.nan
        if not row['n_finite']:
            row.update(minimum=np.nan, maximum=np.nan, max_abs=np.nan)
        rows.append(dict(dataset='SEED-VIG', alpha=alpha, beta=beta, window=window_size, stage=stage, **row))
    summary = pd.DataFrame(rows)
    summary.to_csv(save_path / 'numerical_statistics.csv', index=False)
    expected_windows = data.shape[0] * data.shape[2] * data.shape[3] * ((data.shape[1] + window_size - 1) // window_size)
    pd.DataFrame([dict(alpha=alpha, beta=beta, window=window_size, expected_windows=expected_windows,
                       expected_init_values=data.size, expected_sigma_calls=7 * data.size,
                       observed_init_values=stats['init_arg']['n'], observed_sigma_calls=stats['sigma_arg']['n'],
                       **counts)]).to_csv(save_path / 'window_counts.csv', index=False)
    pd.DataFrame(subject_rows).fillna(0).to_csv(save_path / 'subject_window_counts.csv', index=False)
    pd.DataFrame(failures, columns=['subject', 'channel', 'feature', 'start', 'end_exclusive', 'model', 'error']).to_csv(save_path / 'failed_windows.csv', index=False)
    pd.DataFrame(list(warning_counts.items()), columns=['warning', 'count']).to_csv(save_path / 'warnings.csv', index=False)

    refined = np.stack([r[0] for r in results]).reshape(-1, 17, 25)
    np.save(save_path / 'refined_original.npy', refined)
    comparisons = []
    references = [DATA_PATH / f'NLDS_UKF_alpha_{alpha}_beta_{beta}.npy'] if window_size == 40 else []
    if alpha == beta == 1:
        if window_size == 40:
            references.append(BASE / 'smoth_data_Unlds_sigmoid2_cd.npy')
        references.append(DATA_PATH / f'NLDS_UKF_window_{window_size}.npy')
    for file in references:
        if file.exists():
            previous = np.load(file, mmap_mode='r')
            if previous.shape not in (refined.shape, data.shape):
                comparisons.append(dict(comparison=file.name, status=f'Unexpected reference shape {previous.shape}'))
                continue
            comparisons.append(dict(status='compared', **compare_features(refined, previous, file.name)))
        else:
            comparisons.append(dict(comparison=file.name, status='Reference file missing'))
    if run_linear:
        linear = np.stack([r[1] for r in results]).reshape(refined.shape)
        np.save(save_path / 'refined_linear.npy', linear)
        comparisons.append(dict(status='compared', **compare_features(refined, linear, 'matched_linear_UKF')))
    pd.DataFrame(comparisons).to_csv(save_path / 'feature_comparison.csv', index=False)
    print(summary.to_string(index=False), flush=True)
    print(f'Saved: {save_path}', flush=True)
    return summary


def main():
    SAVE_PATH.mkdir(parents=True, exist_ok=True)
    metadata = dict(python=platform.python_version(), pykalman=version('pykalman'),
                    numpy=version('numpy'), scipy=version('scipy'), pandas=version('pandas'),
                    platform=platform.platform(), numpy_seterr=np.geterr(),
                    window_size=WINDOW_SIZE, n_jobs=N_JOBS, run_grid=RUN_GRID,
                    run_linear=RUN_LINEAR, source_sha256=hashlib.sha256(Path(inspect.getfile(moments2points)).read_bytes()).hexdigest())
    (SAVE_PATH / 'environment.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    (SAVE_PATH / 'moments2points_source.txt').write_text(inspect.getsource(moments2points), encoding='utf-8')
    print(metadata, flush=True)
    if metadata['pykalman'] != '0.11.2':
        print('WARNING: this is not the reported pykalman 0.11.2 environment.', flush=True)
    data = np.load(BASE / 'original_data.npy', mmap_mode='r')
    assert data.shape == (20355, 17, 25), data.shape
    data = data.reshape(23, 885, 17, 25)
    params = list(product([0.1, 0.5, 1, 10], repeat=2)) if RUN_GRID else [(1, 1)]
    if RUN_GRID:
        params.remove((1, 1))
        params.insert(0, (1, 1))
    tables = []
    for alpha, beta in params:
        print(f'Validating alpha={alpha}, beta={beta}', flush=True)
        tables.append(run_validation(data, alpha, beta, WINDOW_SIZE, RUN_LINEAR and alpha == beta == 1))
        pd.concat(tables, ignore_index=True).to_csv(SAVE_PATH / 'all_numerical_statistics.csv', index=False)


if __name__ == '__main__':
    # main()
    from pathlib import Path
    import shutil

    base_path = Path(r"D:\data\feature_smooth_data\seed_vig")
    save_path = base_path / "SEED-VIG" / "pre_process_cd"
    save_path.mkdir(parents=True, exist_ok=True)

    file = base_path / "numerical_validation" / "alpha_1_beta_1_window_40" / "refined_original.npy"

    for name in ["NLDS_UKF_alpha_1_beta_1.npy", "NLDS_UKF_window_40.npy"]:
        target = save_path / name
        if not target.exists():
            shutil.copyfile(file, target)
            print(f"Saved: {name}")
