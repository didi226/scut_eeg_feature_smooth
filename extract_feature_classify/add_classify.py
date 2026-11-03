
import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier
from intra_sub_test import leave_one_subject_out_cv,within_subject_group_cv #within_subject_cv,

path_base = r"E:\data\feature_smooth_data\seed_vig"
files = ['original_data.npy', 'mv_av_filter_data.npy',
         'smoth_data_lds_cd.npy', 'smoth_data_Unlds_sigmoid2_cd.npy']
names = ['Original', 'MA', 'LDS-KF', 'NLDS-UKF']

classifiers = {
    'SVM': make_pipeline(StandardScaler(), SVC()),
    'MLP': make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(128, 64), max_iter=500, random_state=42)),
    'XGBoost': XGBClassifier(n_estimators=200, max_depth=4,
                            learning_rate=0.05, n_jobs=1, random_state=42)
}

cv_funcs = {
    # 'intra': within_subject_cv,
    'inter': leave_one_subject_out_cv,
    'intra_group': within_subject_group_cv
}

labels = np.load(os.path.join(path_base, 'labels-numpy_data.npy')).reshape(23, 885)
labels = LabelEncoder().fit_transform(labels.ravel()).reshape(labels.shape)
results, records = {}, []

for clf_name, clf in classifiers.items():
    for name, file in zip(names, files):
        x = np.load(os.path.join(path_base, file))
        x = x.reshape(23, 885, x.shape[1], x.shape[2])

        for cv_name, cv_func in cv_funcs.items():
            acc, mat = cv_func(x, labels, clf)
            key = f'{clf_name}_{name}_{cv_name}'
            results[key + '_acc'] = np.asarray(acc)
            results[key + '_mat'] = np.asarray(mat)
            records.append([clf_name, name, cv_name, np.mean(acc), np.std(acc)])
            print(f'{key}: {np.mean(acc):.4f} ± {np.std(acc):.4f}')

np.savez('classifier_comparison.npz', **results)
df = pd.DataFrame(records, columns=['Classifier', 'Feature', 'CV', 'Accuracy', 'SD'])
df.to_csv('classifier_comparison.csv', index=False)

# Paired t-tests against original features
for clf_name in classifiers:
    for cv_name in cv_funcs:
        ref = results[f'{clf_name}_Original_{cv_name}_acc']
        for name in names[1:]:
            acc = results[f'{clf_name}_{name}_{cv_name}_acc']
            t, p = stats.ttest_rel(acc, ref, alternative='greater')
            print(f'{clf_name} {cv_name} {name}: t={t:.3f}, p={p:.4f}')
