"""决赛特征工程模块 - 时序特征与统计特征融合"""

import numpy as np
from typing import List


class FeatureEngineer:
    """航迹特征工程器 - 提取具有区分度的航迹特征"""

    def __init__(self, window_size: int = 10):
        """
        初始化

        Args:
            window_size: 滑动窗口大小
        """
        self.window_size = window_size

    def extract_statistical_features(self, track_data: np.ndarray) -> np.ndarray:
        """
        提取统计特征

        Args:
            track_data: shape=(n, 5) [A_m, E_m, R_m, SNR, V_m]

        Returns:
            统计特征向量
        """
        features = []

        for col in range(track_data.shape[1]):
            data = track_data[:, col]
            features.extend([
                np.mean(data),
                np.std(data),
                np.median(data),
                np.max(data) - np.min(data),
                float(np.percentile(data, 75) - np.percentile(data, 25)),
            ])

        return np.array(features)

    def extract_temporal_features(self, track_data: np.ndarray) -> np.ndarray:
        """
        提取时序动态特征

        Args:
            track_data: shape=(n, 5)

        Returns:
            时序特征向量
        """
        if len(track_data) < 3:
            return np.zeros(20)

        features = []

        for col in range(track_data.shape[1]):
            data = track_data[:, col]
            # 一阶差分统计
            diff1 = np.diff(data)
            features.append(np.mean(diff1))
            features.append(np.std(diff1))

            # 二阶差分统计 (加速度特征)
            if len(data) >= 3:
                diff2 = np.diff(diff1)
                features.append(np.mean(diff2))
                features.append(np.std(diff2))
            else:
                features.extend([0.0, 0.0])

        return np.array(features)

    def extract_motion_pattern(self, track_data: np.ndarray) -> np.ndarray:
        """
        提取运动模式特征 (区分不同目标运动特性)

        无人机: 速度变化大、飞行不规律
        民航: 速度稳定、航线规律
        鸟: 速度较慢、俯仰变化大
        """
        velocity = track_data[:, 4]
        azimuth = track_data[:, 0]
        elevation = track_data[:, 1]
        range_val = track_data[:, 2]

        features = []

        # 速度稳定性 (越大越不稳定)
        features.append(np.std(velocity) / (np.abs(np.mean(velocity)) + 1e-10))

        # 方位变化规律性 (自相关)
        if len(azimuth) > 5:
            az_diff = np.diff(azimuth)
            features.append(np.std(az_diff) / (np.abs(np.mean(az_diff)) + 1e-10))
        else:
            features.append(0.0)

        # 俯仰活动度
        features.append(np.std(elevation))

        # 径向距离变化趋势 (线性度)
        if len(range_val) > 2:
            t = np.arange(len(range_val))
            coeffs = np.polyfit(t, range_val, 1)
            residual = np.std(range_val - np.polyval(coeffs, t))
            features.append(residual / (np.std(range_val) + 1e-10))
        else:
            features.append(0.0)

        # 速度符号变化频率 (加减速频率)
        vel_sign_changes = np.sum(np.diff(np.sign(velocity)) != 0)
        features.append(vel_sign_changes / max(len(velocity) - 1, 1))

        return np.array(features)

    def extract_all(self, track_data: np.ndarray) -> np.ndarray:
        """
        提取所有特征 (融合)

        Args:
            track_data: shape=(n, 5)

        Returns:
            完整特征向量
        """
        stat_feat = self.extract_statistical_features(track_data)
        temp_feat = self.extract_temporal_features(track_data)
        motion_feat = self.extract_motion_pattern(track_data)

        return np.concatenate([stat_feat, temp_feat, motion_feat])

    def extract_realtime_features(self, track_data: np.ndarray,
                                  current_frame: int) -> np.ndarray:
        """
        实时特征提取 (仅使用当前帧及之前的数据)

        Args:
            track_data: 完整航迹数据
            current_frame: 当前帧索引 (从0开始)

        Returns:
            当前帧的特征向量
        """
        # 只使用到current_frame的数据
        available_data = track_data[:current_frame + 1]
        return self.extract_all(available_data)
