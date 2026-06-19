"""决赛数据预处理模块 - 数据清洗、异常值剔除、归一化"""

import numpy as np
import pandas as pd
from typing import List, Tuple
from sklearn.preprocessing import StandardScaler


class DataPreprocessor:
    """航迹数据预处理器"""

    def __init__(self):
        self.scaler = StandardScaler()
        self.is_fitted = False

    def clean_data(self, track_data: np.ndarray) -> np.ndarray:
        """
        数据清洗 - 去除NaN和异常值

        Args:
            track_data: 原始航迹数据, shape=(n, 5)

        Returns:
            清洗后的数据
        """
        # 去除NaN
        mask = ~np.any(np.isnan(track_data), axis=1)
        cleaned = track_data[mask]

        if len(cleaned) < 3:
            return cleaned

        # 基于IQR的异常值检测
        for col in range(cleaned.shape[1]):
            q1 = np.percentile(cleaned[:, col], 25)
            q3 = np.percentile(cleaned[:, col], 75)
            iqr = q3 - q1
            lower = q1 - 3 * iqr
            upper = q3 + 3 * iqr
            col_mask = (cleaned[:, col] >= lower) & (cleaned[:, col] <= upper)
            cleaned = cleaned[col_mask]

        return cleaned

    def normalize(self, data: np.ndarray, fit: bool = False) -> np.ndarray:
        """
        数据标准化

        Args:
            data: 输入数据
            fit: 是否同时拟合scaler

        Returns:
            标准化后的数据
        """
        if fit:
            self.scaler.fit(data)
            self.is_fitted = True

        if self.is_fitted:
            return self.scaler.transform(data)
        return data

    def create_sequences(self, track_data: np.ndarray,
                         seq_length: int = 10) -> np.ndarray:
        """
        创建时序滑动窗口序列 (用于时序模型输入)

        注意: 从第5帧开始输出，禁止使用后续帧数据

        Args:
            track_data: 航迹数据, shape=(n, features)
            seq_length: 序列长度

        Returns:
            序列数据, shape=(num_seqs, seq_length, features)
        """
        n = len(track_data)
        if n < seq_length:
            # 填充至序列长度
            padded = np.zeros((seq_length, track_data.shape[1]))
            padded[-n:] = track_data
            return padded[np.newaxis, :]

        sequences = []
        # 从第5帧(index=4)开始，每帧使用当前及之前的数据
        start_frame = max(4, seq_length - 1)
        for i in range(start_frame, n):
            start = max(0, i - seq_length + 1)
            seq = track_data[start:i + 1]
            if len(seq) < seq_length:
                pad = np.zeros((seq_length - len(seq), track_data.shape[1]))
                seq = np.vstack([pad, seq])
            sequences.append(seq)

        return np.array(sequences) if sequences else np.zeros((0, seq_length, track_data.shape[1]))

    def preprocess_track(self, track_data: np.ndarray,
                         seq_length: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        完整预处理单条航迹

        Args:
            track_data: 原始航迹数据
            seq_length: 序列长度

        Returns:
            (cleaned_data, sequences)
        """
        cleaned = self.clean_data(track_data)
        if len(cleaned) == 0:
            return np.array([]), np.array([])

        sequences = self.create_sequences(cleaned, seq_length)
        return cleaned, sequences
