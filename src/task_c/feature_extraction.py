"""航迹特征提取模块 - 从时序航迹数据提取统计特征"""

import numpy as np
from typing import List, Dict


class FeatureExtractor:
    """航迹特征提取器"""

    # 特征列定义: A_m(方位), E_m(俯仰), R_m(距离), SNR(信噪比), V_m(速度)
    COLUMN_NAMES = ['A_m', 'E_m', 'R_m', 'SNR', 'V_m']

    def __init__(self, feature_names: List[str] = None):
        """
        初始化特征提取器

        Args:
            feature_names: 要提取的特征名列表
        """
        self.feature_names = feature_names or [
            'mean_velocity', 'std_velocity', 'mean_range', 'std_range',
            'mean_snr', 'std_snr', 'mean_azimuth', 'std_azimuth',
            'mean_elevation', 'std_elevation', 'track_length',
            'range_rate', 'azimuth_rate', 'max_velocity', 'min_velocity',
            'velocity_range', 'snr_range', 'mean_abs_elevation',
            'velocity_change_rate', 'range_std_ratio'
        ]

    def extract(self, track_data: np.ndarray) -> np.ndarray:
        """
        从单条航迹提取特征向量

        Args:
            track_data: 航迹数据, shape=(num_points, 5) [A_m, E_m, R_m, SNR, V_m]

        Returns:
            特征向量
        """
        if track_data.shape[0] < 2:
            return np.zeros(len(self.feature_names))

        azimuth = track_data[:, 0]
        elevation = track_data[:, 1]
        range_val = track_data[:, 2]
        snr = track_data[:, 3]
        velocity = track_data[:, 4]

        features = []

        # 速度统计特征
        features.append(np.mean(velocity))        # mean_velocity
        features.append(np.std(velocity))         # std_velocity

        # 距离统计特征
        features.append(np.mean(range_val))       # mean_range
        features.append(np.std(range_val))        # std_range

        # SNR统计特征
        features.append(np.mean(snr))             # mean_snr
        features.append(np.std(snr))              # std_snr

        # 方位统计特征
        features.append(np.mean(azimuth))         # mean_azimuth
        features.append(np.std(azimuth))          # std_azimuth

        # 俯仰统计特征
        features.append(np.mean(elevation))       # mean_elevation
        features.append(np.std(elevation))        # std_elevation

        # 航迹长度
        features.append(float(len(track_data)))   # track_length

        # 距离变化率
        range_diff = np.diff(range_val)
        features.append(np.mean(np.abs(range_diff)) if len(range_diff) > 0 else 0)

        # 方位变化率
        az_diff = np.diff(azimuth)
        features.append(np.mean(np.abs(az_diff)) if len(az_diff) > 0 else 0)

        # 速度极值
        features.append(np.max(np.abs(velocity)))  # max_velocity
        features.append(np.min(np.abs(velocity)))  # min_velocity

        # 速度范围
        features.append(np.max(velocity) - np.min(velocity))  # velocity_range

        # SNR范围
        features.append(np.max(snr) - np.min(snr))  # snr_range

        # 俯仰绝对值均值
        features.append(np.mean(np.abs(elevation)))  # mean_abs_elevation

        # 速度变化率
        vel_diff = np.diff(velocity)
        features.append(np.std(vel_diff) if len(vel_diff) > 0 else 0)

        # 距离标准差比 (归一化)
        features.append(np.std(range_val) / (np.mean(range_val) + 1e-10))

        return np.array(features)

    def extract_batch(self, tracks: List[np.ndarray]) -> np.ndarray:
        """
        批量提取特征

        Args:
            tracks: 航迹列表

        Returns:
            特征矩阵, shape=(num_tracks, num_features)
        """
        features_list = [self.extract(track) for track in tracks]
        return np.array(features_list)
