"""数据关联模块 - 点迹与航迹关联"""

import numpy as np
from typing import List, Tuple, Dict
from .kalman_filter import KalmanTracker


class DataAssociator:
    """数据关联器 - 最近邻/GNN算法"""

    def __init__(self, gate_threshold: float = 50.0,
                 distance_weight: float = 1.0,
                 azimuth_weight: float = 2.0,
                 elevation_weight: float = 2.0,
                 method: str = "nearest_neighbor"):
        """
        初始化数据关联器

        Args:
            gate_threshold: 关联门限 (马氏距离)
            distance_weight: 距离权重
            azimuth_weight: 方位权重
            elevation_weight: 俯仰权重
            method: 关联方法
        """
        self.gate_threshold = gate_threshold
        self.distance_weight = distance_weight
        self.azimuth_weight = azimuth_weight
        self.elevation_weight = elevation_weight
        self.method = method

    def compute_cost_matrix(self, tracks: List[KalmanTracker],
                            measurements: np.ndarray) -> np.ndarray:
        """
        计算关联代价矩阵

        Args:
            tracks: 航迹列表
            measurements: 观测矩阵, shape=(num_meas, 3)

        Returns:
            代价矩阵, shape=(num_tracks, num_meas)
        """
        num_tracks = len(tracks)
        num_meas = len(measurements)
        cost_matrix = np.full((num_tracks, num_meas), np.inf)

        for i, track in enumerate(tracks):
            for j in range(num_meas):
                dist = track.mahalanobis_distance(measurements[j])
                if dist < self.gate_threshold:
                    cost_matrix[i, j] = dist

        return cost_matrix

    def associate(self, tracks: List[KalmanTracker],
                  measurements: np.ndarray) -> Tuple[Dict, List, List]:
        """
        执行数据关联

        Args:
            tracks: 当前航迹列表
            measurements: 当前帧观测值, shape=(num_meas, 3)

        Returns:
            (associations, unassociated_tracks, unassociated_meas):
            - associations: {track_idx: meas_idx}
            - unassociated_tracks: 未关联航迹索引
            - unassociated_meas: 未关联观测索引
        """
        if len(tracks) == 0 or len(measurements) == 0:
            return {}, list(range(len(tracks))), list(range(len(measurements)))

        cost_matrix = self.compute_cost_matrix(tracks, measurements)

        if self.method == "nearest_neighbor":
            return self._nearest_neighbor(cost_matrix)
        else:
            return self._nearest_neighbor(cost_matrix)

    def _nearest_neighbor(self, cost_matrix: np.ndarray) -> Tuple[Dict, List, List]:
        """最近邻关联"""
        num_tracks, num_meas = cost_matrix.shape
        associations = {}
        used_tracks = set()
        used_meas = set()

        while True:
            # 寻找最小代价
            min_val = np.inf
            min_i, min_j = -1, -1
            for i in range(num_tracks):
                if i in used_tracks:
                    continue
                for j in range(num_meas):
                    if j in used_meas:
                        continue
                    if cost_matrix[i, j] < min_val:
                        min_val = cost_matrix[i, j]
                        min_i, min_j = i, j

            if min_val == np.inf or min_i == -1:
                break

            associations[min_i] = min_j
            used_tracks.add(min_i)
            used_meas.add(min_j)

        unassociated_tracks = [i for i in range(num_tracks) if i not in used_tracks]
        unassociated_meas = [j for j in range(num_meas) if j not in used_meas]

        return associations, unassociated_tracks, unassociated_meas
