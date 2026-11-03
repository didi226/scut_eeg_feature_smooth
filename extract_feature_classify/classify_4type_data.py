from intra_sub_test import within_subject_cv,leave_one_subject_out_cv,within_subject_group_cv
import os
from scipy import stats
import numpy as np
from scuteegfe import Feature
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.svm import SVC

def calculate_mv_av_filter_data():
    select_sub = np.delete(np.arange(23), [3, 6])
    file_list_name = ['original_data.npy','smoth_data_lds_cd.npy','smoth_data_Unlds_sigmoid2_cd.npy']
    path_base = r"E:\data\feature_smooth_data\seed_vig"
    labels = np.load(os.path.join(path_base,"labels-numpy_data.npy")).reshape(23, 885)[select_sub, :]
    original_data_path = os.path.join(path_base,file_list_name[0])
    data = np.load (original_data_path)
    data_reshape = data.reshape(23,885,data.shape[1],data.shape[2])
    feature = Feature()
    mv_av_filter_data = []
    for i_sub in range(data_reshape.shape[0]):
        mv_av_filter_data.extend(feature.feature_smooth(data_reshape[i_sub,:,:].copy(), smooth_type = "mv_av_filter", window_size=40))
    mv_av_filter_data = np.array(mv_av_filter_data)
    np.save(os.path.join(path_base,"mv_av_filter_data.npy"), mv_av_filter_data)
if __name__ == '__main__':
    # calculate_mv_av_filter_data()
    data_result = {}
    select_sub = np.arange(23)
    # select_sub = np.delete(np.arange(23), [3, 5])
    file_list_name = ['original_data.npy','mv_av_filter_data.npy','smoth_data_lds_cd.npy','smoth_data_Unlds_sigmoid2_cd.npy']
    path_base = r"E:\data\feature_smooth_data\seed_vig"
    labels = np.load(os.path.join(path_base,"labels-numpy_data.npy")).reshape(23, 885)[select_sub, :]
    classifier = SVC()  # RandomForestClassifier  SVC()#kernel = 'linear'
    for file_name in file_list_name:
        data = np.load (os.path.join(path_base,file_name))
        data_reshape = data.reshape(23, 885, data.shape[1], data.shape[2])[select_sub, :]
        data_result["intra_subject_acc" + file_name], data_result["intra_subject_mat" + file_name] \
            = within_subject_cv(data_reshape, labels, classifier)
        data_result["inter_subject_acc" + file_name],data_result["inter_subject_mat" + file_name] \
            = leave_one_subject_out_cv(data_reshape, labels, classifier)
        data_result["intra_subject_new_acc" + file_name], data_result["intra_subject_new_mat" + file_name] \
            = within_subject_group_cv(data_reshape, labels, classifier)

    print(data_result)
    np.savez("data_result.npz", **data_result)
    data = np.load("data_result.npz")
    for data_type in file_list_name:
        print(data_type,"intra_subject_acc",np.mean(data["intra_subject_acc" + data_type]),np.std(data["intra_subject_acc" + data_type]))
        print(data_type,"inter_subject_acc", np.mean(data["inter_subject_acc" + data_type]),np.std(data["inter_subject_acc" + data_type]))
        print(data_type, "intra_subject_new_acc", np.mean(data["intra_subject_new_acc" + data_type]),
              np.std(data["intra_subject_new_acc" + data_type]))
    for data_type in file_list_name:
        t_value, p_value = stats.ttest_rel(data["intra_subject_acc" + data_type], data["intra_subject_acc" + 'original_data.npy'], alternative = "greater")
        print("intra_subject_", data_type,t_value, p_value)
        t_value, p_value = stats.ttest_rel(data["inter_subject_acc" + data_type], data["inter_subject_acc" + 'original_data.npy'], alternative = "greater")
        print("inter_subject_acc", data_type, t_value, p_value)
        t_value, p_value = stats.ttest_rel(data["intra_subject_new_acc" + data_type], data["intra_subject_new_acc" + 'original_data.npy'], alternative = "greater")
        print("intra_subject_new_acc", data_type, t_value, p_value)
    new_file_list_name = ['Original Feature','Moving-Average Filter Feature','LDS-KF Feature','NLDS-UKF Feature']

    # Convert classification results to long-format DataFrame
    records = []

    for old_name, new_name in zip(file_list_name, new_file_list_name):
        for acc_type, type_name in [('intra_subject_acc', 'Intra-subject'),('inter_subject_acc', 'Inter-subject')]:
            values = np.asarray(data[acc_type + old_name]).ravel()
            for value in values:
                records.append({
                    'Feature': new_name,
                    'Type': type_name,
                    'Value': float(value)
                })

    df = pd.DataFrame(records)

    # Violin plot
    plt.figure(figsize=(12, 6))
    sns.violinplot(
        data=df,
        x='Feature',
        y='Value',
        hue='Type',
        split=True,
        inner='quartile'
    )
    plt.title('Classification Accuracy Across Feature Smoothing Methods')
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.show()

    # Scatter plot
    plt.figure(figsize=(12, 6))
    sns.stripplot(
        data=df,
        x='Feature',
        y='Value',
        hue='Type',
        dodge=True,
        alpha=0.6
    )
    plt.title('Individual Classification Accuracies')
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.show()


