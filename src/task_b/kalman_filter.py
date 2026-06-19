"""卡尔曼滤波模块 - 目标状态估计与预测

原理说明:
    线性卡尔曼滤波器实现目标运动状态的最优估计。采用匀速运动模型(CV Model),
    状态向量包含位置和速度共6维。

    状态方程: x(k+1) = F * x(k) + w(k)    w~N(0,Q)
    观测方程: z(k) = H * x(k) + v(k)       v~N(0,R)

    滤波递推:
    1. 预测: x_pred = F * x, P_pred = F * P * F' + Q
    2. 更新: K = P_pred * H' * (H * P_pred * H' + R)^-1
             x = x_pred + K * (z - H * x_pred)
             P = (I - K * H) * P_pred

    马氏距离用于数据关联中的门限判断:
        d_M = sqrt((z - H*x)' * S^-1 * (z - H*x))
    其中 S = H*P*H' + R 为新息协方差。
"""

import numpy as np
from typing import Tuple


class KalmanTracker:
    """扩展卡尔曼滤波目标跟踪器"""

    def __init__(self, process_noise: float = 1.0,
                 measurement_noise: float = 10.0,
                 dt: float = 1.0):
        """
        初始化卡尔曼跟踪器

        状态向量: [range, azimuth, elevation, v_range, v_azimuth, v_elevation]

        Args:
            process_noise: 过程噪声强度
            measurement_noise: 观测噪声强度
            dt: 时间步长
        """
        self.dt = dt
        self.state_dim = 6
        self.meas_dim = 3

        # 状态转移矩阵 (匀速模型)
        self.F = np.eye(self.state_dim)
        self.F[0, 3] = dt
        self.F[1, 4] = dt
        self.F[2, 5] = dt

        # 观测矩阵
        self.H = np.zeros((self.meas_dim, self.state_dim))
        self.H[0, 0] = 1  # range
        self.H[1, 1] = 1  # azimuth
        self.H[2, 2] = 1  # elevation

        # 过程噪声协方差
        q = process_noise
        self.Q = np.diag([q, q, q, q * 4, q * 4, q * 4])

        # 观测噪声协方差
        r = measurement_noise
        self.R = np.diag([r, r * 0.1, r * 0.1])

        # 状态和协方差初始化
        self.x = np.zeros(self.state_dim)
        self.P = np.eye(self.state_dim) * 1000

    def initialize(self, measurement: np.ndarray):
        """
        用首次观测初始化状态

        Args:
            measurement: [range, azimuth, elevation]
        """
        self.x[:3] = measurement
        self.x[3:] = 0  # 初始速度为0
        self.P = np.eye(self.state_dim) * 100
        self.P[3:, 3:] *= 10

    def predict(self, dt: float = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        状态预测

        Args:
            dt: 时间步长 (若为None使用默认值)

        Returns:
            (predicted_state, predicted_covariance)
        """
        if dt is not None and dt != self.dt:
            F = np.eye(self.state_dim)
            F[0, 3] = dt
            F[1, 4] = dt
            F[2, 5] = dt
        else:
            F = self.F

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q
        return self.x.copy(), self.P.copy()

    def update(self, measurement: np.ndarray) -> np.ndarray:
        """
        状态更新 (卡尔曼增益校正)

        Args:
            measurement: [range, azimuth, elevation]

        Returns:
            更新后的状态
        """
        # 新息
        y = measurement - self.H @ self.x

        # 新息协方差
        S = self.H @ self.P @ self.H.T + self.R

        # 卡尔曼增益
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # 状态更新
        self.x = self.x + K @ y
        I = np.eye(self.state_dim)
        self.P = (I - K @ self.H) @ self.P

        return self.x.copy()

    def get_predicted_measurement(self) -> np.ndarray:
        """获取预测的观测值"""
        return self.H @ self.x

    def get_innovation_covariance(self) -> np.ndarray:
        """获取新息协方差 (用于数据关联门限)"""
        return self.H @ self.P @ self.H.T + self.R

    def mahalanobis_distance(self, measurement: np.ndarray) -> float:
        """
        计算马氏距离 (用于关联判断)

        Args:
            measurement: 观测值

        Returns:
            马氏距离
        """
        y = measurement - self.get_predicted_measurement()
        S = self.get_innovation_covariance()
        d = y.T @ np.linalg.inv(S) @ y
        return float(np.sqrt(d))
