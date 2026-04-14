import scipy.io
import os
import mat73

# 替换为你实际的路径 (注意 Windows 路径需要转义或加 r)
file_path = r"D:\DATA\TMS-TBS-rsEEG\data\sub-01\ses-01\sub-01_ses-01_post-rest_run-01.mat"

# 找一个具体的文件路径测试一下
mat_data = mat73.loadmat(file_path)

eeg_data = mat_data['data'] # ['fsample', 'hdr', 'label', 'time', 'trial'])
trials = eeg_data['trial']
print("Type of trials:", type(trials))

# FieldTrip 的 trial 通常是一个列表（List），里面包含很多段切好的数据
if isinstance(trials, list):
    print(f"这是一个列表，包含 {len(trials)} 个 trial (片段)")
    # 看第一个片段的形状
    first_trial = trials[0]
    print(f"第一个片段的形状 (Channels, Time): {first_trial.shape}")

# 或者是直接的一个大矩阵
elif hasattr(trials, 'shape'):
    print(f"这是一个大矩阵，形状是: {trials.shape}")
print(eeg_data['fsample'])