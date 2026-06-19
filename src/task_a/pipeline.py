"""任务a处理流水线 - 完整的雷达信号处理链"""

import numpy as np
import pandas as pd
from typing import Dict

from .pulse_compression import PulseCompressor
from .coherent_integration import CoherentIntegrator
from .cfar_detection import CFARDetector
from .parameter_estimation import ParameterEstimator


class TaskAPipeline:
    """任务a完整处理流水线"""

    def __init__(self, config: dict):
        """
        初始化处理流水线

        Args:
            config: 任务a配置字典
        """
        pc_cfg = config.get('pulse_compression', {})
        ci_cfg = config.get('coherent_integration', {})
        cfar_cfg = config.get('cfar', {})
        est_cfg = config.get('estimation', {})

        self.pulse_compressor = PulseCompressor(
            bandwidth=pc_cfg.get('bandwidth', 10.0e6),
            pulse_width=pc_cfg.get('pulse_width', 10.0e-6),
            sample_rate=pc_cfg.get('sample_rate', 20.0e6)
        )

        self.integrator = CoherentIntegrator(
            num_cpi=ci_cfg.get('num_cpi', 300),
            fft_size=ci_cfg.get('fft_size', 512)
        )

        self.detector = CFARDetector(
            guard_cells=cfar_cfg.get('guard_cells', 4),
            reference_cells=cfar_cfg.get('reference_cells', 16),
            pfa=cfar_cfg.get('pfa', 1.0e-6),
            method=cfar_cfg.get('method', 'CA-CFAR')
        )

        self.estimator = ParameterEstimator(
            range_resolution=est_cfg.get('range_resolution', 15.0),
            velocity_resolution=est_cfg.get('velocity_resolution', 1.0),
            num_range_bins=pc_cfg.get('num_range_bins', 8000),
            fft_size=ci_cfg.get('fft_size', 512)
        )

    def process(self, signal_data: np.ndarray) -> Dict:
        """
        执行完整处理流程

        Args:
            signal_data: 原始雷达回波信号, shape=(num_pulses, num_range_bins)

        Returns:
            处理结果字典
        """
        # Step 1: 脉冲压缩
        compressed = self.pulse_compressor.compress(signal_data)

        # Step 2: 相参积累 (MTD)
        rd_map = self.integrator.integrate(compressed)

        # Step 3: CFAR检测
        rd_power = self.integrator.get_rd_power(rd_map)
        detections = self.detector.detect_2d(rd_power)

        # Step 4: 参数估计
        results = self.estimator.estimate_all(rd_map, detections)

        # 添加中间结果
        results['rd_map'] = rd_map
        results['detections_raw'] = detections

        return results

    def generate_submission(self, results: Dict) -> pd.DataFrame:
        """
        生成提交格式的CSV

        Args:
            results: 处理结果

        Returns:
            DataFrame: 提交格式
        """
        n = results['num_targets']
        if n == 0:
            return pd.DataFrame(columns=['目序', '距', '速', '加度'])

        df = pd.DataFrame({
            '目序': range(1, n + 1),
            '距': [int(r) for r in results['ranges']],
            '速': [int(v) for v in results['velocities']],
            '加度': [int(a) for a in results['accelerations']]
        })
        return df
