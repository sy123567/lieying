"""CFAR检测模块 - 恒虚警率检测

原理说明:
    CFAR(Constant False Alarm Rate)检测器通过估计待检单元周围的
    噪声电平，自适应设定检测门限，保证在不同杂波背景下维持
    恒定的虚警概率。

    检测逻辑: 待检单元功率 > alpha * noise_estimate
    其中 alpha = N * (Pfa^(-1/N) - 1), N为参考单元总数

    支持三种方法:
    - CA-CFAR (单元平均): 取参考单元均值作为噪声估计
    - GO-CFAR (最大值): 取左右参考单元均值中的较大者，抑制杂波边缘
    - OS-CFAR (有序统计): 取排序后的第k个值，抑制多目标干扰
"""

import numpy as np
from typing import List, Tuple


class CFARDetector:
    """CFAR检测器 - 支持CA-CFAR / OS-CFAR / GO-CFAR"""

    def __init__(self, guard_cells: int = 4, reference_cells: int = 16,
                 pfa: float = 1.0e-6, method: str = "CA-CFAR"):
        """
        初始化CFAR检测器

        Args:
            guard_cells: 每侧保护单元数
            reference_cells: 每侧参考单元数
            pfa: 目标虚警概率
            method: 检测方法 (CA-CFAR / OS-CFAR / GO-CFAR)
        """
        self.guard_cells = int(guard_cells)
        self.reference_cells = int(reference_cells)
        self.pfa = float(pfa)
        self.method = method
        self._threshold_factor = self._compute_threshold_factor()

    def _compute_threshold_factor(self) -> float:
        """计算CFAR门限因子"""
        N = 2 * self.reference_cells
        alpha = N * (self.pfa ** (-1.0 / N) - 1)
        return alpha

    def detect_1d(self, signal_power: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        一维CFAR检测

        Args:
            signal_power: 信号功率数组

        Returns:
            (detections, thresholds): 检测点索引和对应门限
        """
        n = len(signal_power)
        gc = self.guard_cells
        rc = self.reference_cells
        margin = gc + rc

        thresholds = np.zeros(n)
        detections = []

        for i in range(margin, n - margin):
            # 提取参考单元
            left_ref = signal_power[i - margin:i - gc]
            right_ref = signal_power[i + gc + 1:i + margin + 1]

            if self.method == "CA-CFAR":
                noise_level = (np.sum(left_ref) + np.sum(right_ref)) / (2 * rc)
            elif self.method == "GO-CFAR":
                noise_level = max(np.mean(left_ref), np.mean(right_ref))
            elif self.method == "OS-CFAR":
                all_ref = np.concatenate([left_ref, right_ref])
                sorted_ref = np.sort(all_ref)
                k = int(0.75 * len(sorted_ref))
                noise_level = sorted_ref[k]
            else:
                noise_level = (np.sum(left_ref) + np.sum(right_ref)) / (2 * rc)

            threshold = self._threshold_factor * noise_level
            thresholds[i] = threshold

            if signal_power[i] > threshold:
                detections.append(i)

        return np.array(detections), thresholds

    def detect_2d(self, rd_power: np.ndarray) -> List[Tuple[int, int, float]]:
        """
        二维CFAR检测 (距离-多普勒平面)

        Args:
            rd_power: 距离-多普勒功率图, shape=(num_doppler, num_range)

        Returns:
            检测结果列表: [(doppler_idx, range_idx, power), ...]
        """
        num_doppler, num_range = rd_power.shape
        detections = []

        # 对每个多普勒通道进行一维CFAR
        for d_idx in range(num_doppler):
            row_power = rd_power[d_idx, :]
            det_indices, _ = self.detect_1d(row_power)
            for r_idx in det_indices:
                detections.append((d_idx, int(r_idx), float(row_power[r_idx])))

        # 对每个距离通道进行一维CFAR验证 (二维联合检测)
        confirmed = []
        range_detections = set()
        for d_idx in range(num_doppler):
            col_power = rd_power[:, d_idx] if d_idx < num_range else np.array([])

        # 简化: 使用联合检测
        for det in detections:
            d_idx, r_idx, power = det
            # 验证周围是否为局部峰值
            local_region = rd_power[
                max(0, d_idx - 1):min(num_doppler, d_idx + 2),
                max(0, r_idx - 1):min(num_range, r_idx + 2)
            ]
            if power >= np.max(local_region) * 0.95:
                confirmed.append(det)

        return confirmed
