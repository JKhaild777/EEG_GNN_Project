import os
import glob
from scipy.fftpack import hilbert
import torch
import numpy as np
import mat73
import scipy.io
from scipy import signal
from scipy.signal import welch
from torch_geometric.data import Data, InMemoryDataset
from sklearn.model_selection import LeaveOneOut


class MOFFADataset(InMemoryDataset):
    def __init__(self, root, transform=None, pre_transform=None):
        super(MOFFADataset, self).__init__(root, transform, pre_transform)
        # 加载处理好的数据
        # self.processed_paths[0] = root + processed_dir +文件名
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return ['moffa_final_graphs.pt']

    # ============================================================
    #  公用工具区 (Static Methods) - 供外部直接调用
    # ============================================================

    @staticmethod
    def read_raw_file(file_path):
        """工具1：读取 .mat 文件 (双保险机制)"""
        # --- 方案 A: 尝试 mat73 ---
        # 定义一个变量存错误信息
        mat73_error_msg = ""
        try:
            mat = mat73.loadmat(file_path)
            full_signal = mat['data']['trial'][0]
            if full_signal.shape[0] > full_signal.shape[1]: 
                full_signal = full_signal.T
            return full_signal
            
        except Exception as e:
            # 【关键修改】把错误信息转存成字符串，防止变量被 Python 销毁
            mat73_error_msg = str(e)
            # print(f"DEBUG: Mat73 failed: {mat73_error_msg}") # 调试用

        # --- 方案 B: 尝试 scipy ---
        try:
            mat = scipy.io.loadmat(file_path)
            # scipy 读取层级深
            full_signal = mat['data']['trial'][0, 0][0, 0]
            
            if full_signal.shape[0] > full_signal.shape[1]: 
                full_signal = full_signal.T
            return full_signal
            
        except Exception as e_scipy:
            raise RuntimeError(f"双保险全挂！\n  Mat73错在: {mat73_error_msg}\n  Scipy错在: {e_scipy}")

    @staticmethod
    def preprocess_signal(raw_data, fs_orig=2048):
        """工具2：全套预处理 (降采样 + 滤波 + 重参考)"""
        eeg_data = raw_data[:64, :]  # 选前64个通道

        target_fs = 256
        downsample_factor = int(fs_orig / target_fs)
        # decimate 自带抗混叠滤波，防止高频噪音混入低频
        data_downsampled = signal.decimate(eeg_data, downsample_factor, axis=-1)

        # 带通滤波 1-45Hz
        nyq = 0.5 * target_fs
        b, a = signal.butter(4, [1.0 / nyq, 45.0 / nyq], btype='band')
        # filtfilt 双向滤波，保证零相位偏移 (这对计算相关性至关重要)
        data_filtered = signal.filtfilt(b, a, data_downsampled, axis=-1)

        # 重参考 (CAR): 减去全脑平均值，消除共模干扰
        average = np.mean(data_filtered, axis=0, keepdims=True)
        data_car = data_filtered - average

        return data_car, target_fs

    @staticmethod
    def compute_de_features(segment, fs=256):
        """
        工具3：计算 DE (微分熵) 特征
        Input: segment (Channels, Time)
        Output: features (Channels, 5)
        """
        # 定义频带: Delta, Theta, Alpha, Beta, Gamma
        bands = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
        psd_features = []

        for ch_idx in range(segment.shape[0]):
            ch_data = segment[ch_idx]
            # Welch法计算功率谱, nperseg=fs 意味着频率分辨率为1Hz
            freqs, psd = welch(ch_data, fs=fs, nperseg=fs)

            channel_powers = []
            for low, high in bands:
                # 找到频带对应的频率索引
                idx = np.logical_and(freqs >= low, freqs <= high)

                if np.sum(idx) > 0:
                    raw_power = np.mean(psd[idx])
                    # 【核心升级】取对数！这就是微分熵 (DE)
                    # + 1e-12 是为了防止 raw_power 为 0 导致 log 报错
                    # Log 操作解决了能量值的“贫富差距”问题
                    power = np.log(raw_power + 1e-12)
                else:
                    power = 0.0
                channel_powers.append(power)

            psd_features.append(channel_powers)

        return np.array(psd_features)

    @staticmethod
    def calc_lz_complexity(binary_sequence):
        """
        计算 Lempel-Ziv Complexity 的核心算法
        输入: 0/1 序列 (numpy array)
        输出: 复杂度数值 (int)
        """
        n = len(binary_sequence)
        c = 1
        l = 1
        i = 0
        k = 1
        k_max = 1
        stop = False

        while not stop:
            if binary_sequence[i + k - 1] == binary_sequence[l + k - 1]:
                k += 1
                if l + k > n:
                    c += 1
                    stop = True
            else:
                if k > k_max:
                    k_max = k
                i += 1
                if i == l:
                    c += 1
                    l += k_max
                    if l + 1 > n:
                        stop = True
                    else:
                        i = 0
                        k = 1
                        k_max = 1
                else:
                    k = 1
        return c

    @staticmethod
    def compute_lzc_features(segment):
        """
        批量计算所有通道的 LZC
        输入: segment (64, 512)
        输出: features (64, 1)
        """
        lzc_features = []
        # 1. 二值化 (Binarization)
        # 通常以【中位数】或【均值】为阈值，大于为1，小于为0
        # 这里使用均值
        means = np.mean(segment, axis=1, keepdims=True)
        binary_matrix = (segment > means).astype(int)

        # 2. 逐通道计算
        for ch in range(binary_matrix.shape[0]):
            seq = binary_matrix[ch]
            c = MOFFADataset.calc_lz_complexity(seq)

            # 归一化 LZC (Normalized LZC)
            # 通常除以 n / log2(n) 消除长度影响
            n = len(seq)
            norm_c = c * np.log2(n) / n
            lzc_features.append([norm_c])

        return np.array(lzc_features)


    @staticmethod
    def compute_plv_connectivity(segment):
        """
        计算相位锁值 (Phase Locking Value)
        输入: (Channels, Time)
        输出: (Channels, Channels) 的邻接矩阵，范围 [0, 1]
        """
        n_channels, n_time = segment.shape
        
        analytic_signal = np.zeros((n_channels, n_time), dtype=np.complex128)

        # 1. 希尔伯特变换 (获取解析信号)
        # 结果是复数，包含幅度和相位信息
        for i in range(n_channels):
            analytic_signal[i] = hilbert(segment[i])

        # 2. 归一化幅度，只保留相位信息 (单位向量)
        # 公式: e^(i*phi) = signal / |signal|
        phase_data = analytic_signal / (np.abs(analytic_signal) + 1e-12)
        
        # 3. 计算 PLV 矩阵 (利用矩阵乘法加速)
        # PLV = | (1/T) * sum( e^(i*(phi1 - phi2)) ) |
        # 等价于: | (1/T) * (phase_matrix @ phase_matrix.H) |
        # conj() 是共轭，.T 是转置
        # 这一步计算了所有通道两两之间的相位差平均值
        plv_matrix = np.dot(phase_data, phase_data.conj().T) / n_time
        
        # 4. 取模 (Absolute value)
        plv_matrix = np.abs(plv_matrix)
        
        return plv_matrix

    @staticmethod
    def compute_hjorth_features(segment):
        """
        计算 Hjorth 参数 (Activity, Mobility, Complexity)
        输入: (Channels, Time) -> (64, 512)
        输出: (Channels, 2) -> 我们通常只取 Mobility 和 Complexity，因为 Activity 和方差(DE)重复了
        """
        # 一阶差分 (First derivative)
        diff1 = np.diff(segment, axis=1)
        # 二阶差分 (Second derivative)
        diff2 = np.diff(diff1, axis=1)
        
        # 计算方差 (Variance)
        var_zero = np.var(segment, axis=1)
        var_d1 = np.var(diff1, axis=1)
        var_d2 = np.var(diff2, axis=1)
        
        # Mobility: sqrt(var(y') / var(y))
        mobility = np.sqrt(var_d1 / (var_zero + 1e-12))
        
        # Complexity: mobility(y') / mobility(y)
        mobility_d1 = np.sqrt(var_d2 / (var_d1 + 1e-12))
        complexity = mobility_d1 / (mobility + 1e-12)
        
        # 拼接 Mobility 和 Complexity (64, 2)
        return np.stack([mobility, complexity], axis=1)
    
    @staticmethod
    def create_graph_data(segment, fs=256, y_label=None, sub_id=None, run_id=None):
        """
        工具4：DE建图
        """
        # 1. 计算 DE 特征 (64, 5)
        feat_de = MOFFADataset.compute_de_features(segment, fs)

        # 2. 计算 Hjorth (64, 2)
        # feat_hjorth = MOFFADataset.compute_hjorth_features(segment)

        # 3. 拼接 -> 变成 (64, 7) 个特征
        # feat_combined = np.hstack([feat_de, feat_hjorth])
        # 2. 计算 LZC 特征 (64, 1)
        # feat_lzc = MOFFADataset.compute_lzc_features(segment)

        # 对每个图的节点特征做标准化
        # feat_mean = feat_de.mean(axis=0, keepdims=True)
        # feat_std = feat_de.std(axis=0, keepdims=True) + 1e-6
        # feat_norm = (feat_de - feat_mean) / feat_std
        # x = torch.tensor(feat_norm, dtype=torch.float)

        x = torch.tensor(feat_de, dtype=torch.float) # 直接传入原始特征

        # x = torch.tensor(feat_norm, dtype=torch.float)

        # 用plv连边
        # plv_matrix = MOFFADataset.compute_plv_connectivity(segment)
        # if np.isnan(plv_matrix).any(): return None
        
        # 1. 计算相关系数矩阵  k-NN 建图
        corr_matrix = np.corrcoef(segment)
        if np.isnan(corr_matrix).any(): return None
        # 2. 绝对值化 (只看关联强度，不看正负)
        abs_corr = np.abs(corr_matrix)
        np.fill_diagonal(abs_corr, 0)

        # 3. k-NN 逻辑：每个节点只连 k 个最强的邻居
        k = 5
        num_nodes = abs_corr.shape[0]
         # argsort 从小到大排序，我们取最后 k 个 (即最大的 k 个)
        topk_indices = np.argsort(abs_corr, axis=1)[:, -k:]
        # 构建 source 和 target 列表
        rows = []
        cols = []
        edge_weights = [] # 用来存相关系数值

        for r in range(num_nodes):
            for c in topk_indices[r]:
                # if r != c: # 去掉自环
                rows.append(r)
                cols.append(c)
                    # C. 把对应的 PLV 值存下来
                edge_weights.append(abs_corr[r, c])

        if len(rows) == 0: return None 
        edge_index = torch.tensor(np.array([rows, cols]), dtype=torch.long)
        edge_attr = torch.tensor(edge_weights, dtype=torch.float).unsqueeze(1)

        # 封装
        data_dict = {'x': x, 'edge_index': edge_index, 'edge_attr': edge_attr}
        
        if y_label is not None: data_dict['y'] = torch.tensor([y_label], dtype=torch.long)
        if sub_id is not None: data_dict['subject_id'] = torch.tensor([sub_id], dtype=torch.long)
        if run_id is not None:data_dict['run_id'] = torch.tensor([run_id], dtype=torch.long)
        return Data(**data_dict)

    # ============================================================
    #  内部处理流程 (Process) - 自动调用上面的工具
    # ============================================================
    def process(self):
        data_list = []
        raw_data_path = "/home/dataset/tms/data"
        amplitude_threshold = 150.0  # 坏段剔除阈值

        global_run_counter = 0

        # subjects = glob.glob(os.path.join(raw_data_path, "sub-*"))
        subjects = sorted(glob.glob(os.path.join(raw_data_path, "sub-*")))

        for sub_path in subjects:
            # sessions = glob.glob(os.path.join(sub_path, "ses-*"))
            sessions = sorted(glob.glob(os.path.join(sub_path, "ses-*")))
            for ses_path in sessions:
                # 使用宽泛匹配防止符号错误
                all_files = sorted(glob.glob(os.path.join(ses_path, "*")))
                mat_files = [f for f in all_files if f.lower().endswith('.mat')]
                # mat_files = glob.glob(os.path.join(ses_path, "*.mat"))

                for file_path in mat_files:
                    filename = os.path.basename(file_path)

                    # 文件名过滤
                    if 'rest' not in filename or 'run' not in filename: continue

                    # 确定标签
                    if "pre" in filename:
                        y_label = 0
                    elif "post" in filename:
                        y_label = 1
                    else:
                        continue

                    print(f"Processing: {filename} ...")

                    try:
                        # 分割文件名，找到 sub-xx 部分
                        parts = filename.split('_')
                        sub_part = parts[0] # 应该是 "sub-01"
                        sub_id = int(sub_part.split('-')[1]) # 取出 1
                    except:
                        sub_id = 0 # 解析失败兜底

                    current_run_id = global_run_counter
                    global_run_counter += 1

                    # 1. 调用工具：读取
                    try:
                        full_signal = MOFFADataset.read_raw_file(file_path)
                    except Exception as e:
                        print(f"读取错误: {e}")
                        continue

                    # 2. 调用工具：预处理
                    try:
                        clean_signal, fs_new = MOFFADataset.preprocess_signal(full_signal, 2048)
                    except Exception as e:
                        print(f"预处理错误: {e}")
                        continue

                    # 3. 切片循环
                    window_size = 512
                    stride = 512
                    n_times = clean_signal.shape[1]

                    for start in range(0, n_times - window_size, stride):
                        end = start + window_size
                        segment = clean_signal[:, start:end]

                        # 坏段剔除: 简单暴力，有超过阈值的点就扔掉
                        if np.max(np.abs(segment)) > amplitude_threshold:
                            continue

                            # 4. 调用工具：建图并封装
                        data = MOFFADataset.create_graph_data(segment, fs_new, y_label, sub_id, run_id=current_run_id)

                        if data is not None:
                            data_list.append(data)

        # 记得删掉 processed 文件夹再运行！
        # collate: 把 56,000 个小图拼成一个巨大的矩阵
        # data.x: (总节点数, 5) ≈ (3632896, 5)
        # slices: 目录，告诉程序每个图在大矩阵里的起止位置
        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])

        print(f"处理完成！最终清洗后的样本数: {len(data_list)}")


if __name__ == "__main__":
    import shutil
    if os.path.exists("pyg_data/processed"):
        shutil.rmtree("pyg_data/processed")

    dataset = MOFFADataset(root="pyg_data")