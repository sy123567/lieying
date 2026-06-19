"""参数估计模块 - 多目标运动参数估计"""

import numpy as np
from typing import Dict, List, Tuple


class ParameterEstimator:
    """多目标参数估计器"""

    def __init__(self, range_resolution: float = 15.0,
                 velocity_resolution: float = 1.0,
                 num_range_bins: int = 8000, fft_size: int = 512):
        """
        初始化参数估计器

        Args:
            range_resolution: 距离分辨率 (m)
            velocity_resolution: 速度分辨率 (m/s)
            num_range_bins: 距离采样点数
            fft_size: 多普勒FFT点数
        """
        self.range_resolution = float(range_resolution)
        self.velocity_resolution = float(velocity_resolution)
        self.num_range_bins = int(num_range_bins)
        self.fft_size = int(fft_size)

    def estimate_range(self, range_indices: np.ndarray) -> np.ndarray:
        """
        估计目标距离

        Args:
            range_indices: 距离单元索引

        Returns:
            估计的距离值 (m)
        """
        return range_indices * self.range_resolution

    def estimate_velocity(self, doppler_indices: np.ndarray) -> np.ndarray:
        """
        估计目标速度

        Args:
            doppler_indices: 多普勒单元索引

        Returns:
            估计的速度值 (m/s)
        """
        centered_indices = doppler_indices - self.fft_size / 2
        return centered_indices * self.velocity_resolution

    def estimate_acceleration(self, rd_map: np.ndarray,
                              detections: List[Tuple[int, int, float]],
                              num_sub_cpi: int = 3) -> np.ndarray:
        """
        估计目标加速度 (基于子CPI速度变化)

        Args:
            rd_map: 距离-多普勒图
            detections: 检测结果列表
            num_sub_cpi: 子CPI数量

        Returns:
            各目标加速度估计 (m/s^2)
        """
        if not detections:
            return np.array([])

        accelerations = []
        for det in detections:
            d_idx, r_idx, _ = det
            # 在检测点附近进行细化的频率估计以推导加速度
            # 使用二次插值获取精确多普勒频率
            if 1 <= d_idx < self.fft_size - 1:
                mag = np.abs(rd_map[:, r_idx])
                y0 = mag[d_idx - 1]
                y1 = mag[d_idx]
                y2 = mag[d_idx + 1]
                # 二次插值修正
                delta = 0.5 * (y2 - y0) / (2 * y1 - y0 - y2 + 1e-10)
                refined_doppler = d_idx + delta
            else:
                refined_doppler = d_idx

            # 加速度通过线性调频率估计
            # 简化模型: 使用检测点周围的相位变化率
            acc = self._estimate_chirp_rate(rd_map, r_idx, d_idx)
            accelerations.append(acc)

        return np.array(accelerations)

    def _estimate_chirp_rate(self, rd_map: np.ndarray, r_idx: int,
                             d_idx: int) -> float:
        """
        通过Keystone变换或相位差法估计调频率(加速度)

        简化实现: 基于检测点附近的相位梯度
        """
        num_doppler = rd_map.shape[0]
        col = rd_map[:, r_idx]

        # 计算瞬时频率的变化率
        phase = np.angle(col)
        phase_unwrapped = np.unwrap(phase)

        # 在检测点附近拟合二次相位模型
        window = 10
        start = max(0, d_idx - window)
        end = min(num_doppler, d_idx + window + 1)
        indices = np.arange(start, end)

        if len(indices) < 3:
            return 0.0

        phase_segment = phase_unwrapped[start:end]
        # 二次拟合: phase = a*t^2 + b*t + c, acceleration ~ 2a
        coeffs = np.polyfit(indices - d_idx, phase_segment, 2)
        chirp_rate = 2 * coeffs[0] * self.velocity_resolution
        return chirp_rate

    def estimate_all(self, rd_map: np.ndarray,
                     detections: List[Tuple[int, int, float]]) -> Dict:
        """
        综合估计所有参数

        Args:
            rd_map: 距离-多普勒图
            detections: 检测结果列表 [(doppler_idx, range_idx, power), ...]

        Returns:
            估计结果字典
        """
        if not detections:
            return {
                'num_targets': 0,
                'ranges': [],
                'velocities': [],
                'accelerations': []
            }

        doppler_indices = np.array([d[0] for d in detections])
        range_indices = np.array([d[1] for d in detections])

        ranges = self.estimate_range(range_indices)
        velocities = self.estimate_velocity(doppler_indices)
        accelerations = self.estimate_acceleration(rd_map, detections)

        return {
            'num_targets': len(detections),
            'ranges': ranges.tolist(),
            'velocities': velocities.tolist(),
            'accelerations': accelerations.tolist()
        }
