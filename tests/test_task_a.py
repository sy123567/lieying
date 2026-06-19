"""任务a单元测试 - 雷达信号处理模块测试"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from src.task_a.pulse_compression import PulseCompressor
from src.task_a.coherent_integration import CoherentIntegrator
from src.task_a.cfar_detection import CFARDetector
from src.task_a.parameter_estimation import ParameterEstimator
from src.task_a.pipeline import TaskAPipeline


class TestPulseCompressor:
    """脉冲压缩器测试"""

    def setup_method(self):
        self.pc = PulseCompressor(bandwidth=10e6, pulse_width=10e-6, sample_rate=20e6)

    def test_init(self):
        assert self.pc.bandwidth == 10e6
        assert self.pc.pulse_width == 10e-6
        assert self.pc.chirp_rate == 10e6 / 10e-6

    def test_generate_reference(self):
        ref = self.pc.generate_reference()
        assert ref is not None
        assert len(ref) == int(10e-6 * 20e6)  # 200 samples
        assert ref.dtype == complex

    def test_compress_shape(self):
        num_pulses, num_range_bins = 10, 1000
        signal = np.random.randn(num_pulses, num_range_bins) + \
                 1j * np.random.randn(num_pulses, num_range_bins)
        self.pc.generate_reference()
        compressed = self.pc.compress(signal)
        assert compressed.shape == (num_pulses, num_range_bins)

    def test_compress_snr_improvement(self):
        """验证脉冲压缩后SNR提升"""
        num_pulses, num_range_bins = 10, 1000
        # 在某个距离单元注入信号
        signal = np.random.randn(num_pulses, num_range_bins) * 0.01 + \
                 1j * np.random.randn(num_pulses, num_range_bins) * 0.01
        target_range = 500
        ref = self.pc.generate_reference()
        for p in range(num_pulses):
            signal[p, target_range:target_range + len(ref)] += ref * 1.0

        compressed = self.pc.compress(signal)
        # 压缩后目标峰值应该更高
        peak_power = np.max(np.abs(compressed[:, target_range - 50:target_range + 50]) ** 2)
        noise_power = np.mean(np.abs(compressed[:, :100]) ** 2)
        snr = peak_power / (noise_power + 1e-20)
        assert snr > 10  # SNR应明显提升

    def test_range_resolution(self):
        resolution = self.pc.get_range_resolution()
        assert resolution == pytest.approx(15.0, rel=0.01)  # c/(2*B)


class TestCoherentIntegrator:
    """相参积累器测试"""

    def setup_method(self):
        self.ci = CoherentIntegrator(num_cpi=64, fft_size=128)

    def test_integrate_shape(self):
        signal = np.random.randn(64, 1000) + 1j * np.random.randn(64, 1000)
        rd_map = self.ci.integrate(signal)
        assert rd_map.shape == (128, 1000)

    def test_integrate_doppler_peak(self):
        """验证特定多普勒频率的目标能被正确积累"""
        num_pulses = 64
        fft_size = 128
        num_range = 500
        ci = CoherentIntegrator(num_cpi=num_pulses, fft_size=fft_size)

        # 生成含有特定多普勒频率的信号
        signal = np.random.randn(num_pulses, num_range) * 0.01 + \
                 1j * np.random.randn(num_pulses, num_range) * 0.01

        # 在距离单元200处注入多普勒频率为0.2的目标
        doppler_freq = 0.2
        target_range = 200
        for p in range(num_pulses):
            signal[p, target_range] += np.exp(1j * 2 * np.pi * doppler_freq * p)

        rd_map = ci.integrate(signal)
        rd_mag = ci.get_rd_magnitude(rd_map)

        # 检测峰值位置
        peak_idx = np.unravel_index(np.argmax(rd_mag), rd_mag.shape)
        assert peak_idx[1] == target_range

    def test_power_calculation(self):
        signal = np.ones((10, 100)) + 1j * np.ones((10, 100))
        ci = CoherentIntegrator(num_cpi=10, fft_size=16)
        rd_map = ci.integrate(signal)
        power = ci.get_rd_power(rd_map)
        assert np.all(power >= 0)


class TestCFARDetector:
    """CFAR检测器测试"""

    def setup_method(self):
        self.detector = CFARDetector(guard_cells=2, reference_cells=8, pfa=1e-4)

    def test_detect_1d_no_target(self):
        """纯噪声不应有检测"""
        noise = np.random.exponential(1.0, 1000)
        detections, thresholds = self.detector.detect_1d(noise)
        # 虚警率应该很低
        false_alarm_rate = len(detections) / 1000
        assert false_alarm_rate < 0.05  # 远低于5%

    def test_detect_1d_with_target(self):
        """有明显目标时应能检测到"""
        noise = np.random.exponential(1.0, 1000)
        noise[500] = 100.0  # 强目标
        detections, _ = self.detector.detect_1d(noise)
        assert 500 in detections

    def test_detect_2d(self):
        """二维CFAR测试"""
        rd_power = np.random.exponential(1.0, (64, 500))
        rd_power[32, 250] = 200.0  # 注入目标
        detections = self.detector.detect_2d(rd_power)
        assert len(detections) > 0
        # 验证检测到目标位置
        det_positions = [(d[0], d[1]) for d in detections]
        assert (32, 250) in det_positions

    def test_threshold_factor(self):
        """验证门限因子计算"""
        assert self.detector._threshold_factor > 0


class TestParameterEstimator:
    """参数估计器测试"""

    def setup_method(self):
        self.estimator = ParameterEstimator(
            range_resolution=15.0, velocity_resolution=1.0,
            num_range_bins=8000, fft_size=512
        )

    def test_estimate_range(self):
        indices = np.array([100, 200, 300])
        ranges = self.estimator.estimate_range(indices)
        assert ranges[0] == pytest.approx(1500.0)
        assert ranges[1] == pytest.approx(3000.0)

    def test_estimate_velocity(self):
        indices = np.array([256, 356, 156])  # center=256
        velocities = self.estimator.estimate_velocity(indices)
        assert velocities[0] == pytest.approx(0.0)
        assert velocities[1] == pytest.approx(100.0)
        assert velocities[2] == pytest.approx(-100.0)

    def test_estimate_all_empty(self):
        rd_map = np.zeros((512, 8000), dtype=complex)
        results = self.estimator.estimate_all(rd_map, [])
        assert results['num_targets'] == 0

    def test_estimate_all_with_detections(self):
        rd_map = np.random.randn(512, 8000) + 1j * np.random.randn(512, 8000)
        detections = [(256, 1000, 100.0), (300, 2000, 80.0)]
        results = self.estimator.estimate_all(rd_map, detections)
        assert results['num_targets'] == 2
        assert len(results['ranges']) == 2
        assert len(results['velocities']) == 2


class TestTaskAPipeline:
    """任务a流水线集成测试"""

    def test_pipeline_creation(self):
        config = {
            'pulse_compression': {'bandwidth': 10e6, 'pulse_width': 10e-6,
                                  'sample_rate': 20e6, 'num_range_bins': 8000},
            'coherent_integration': {'num_cpi': 300, 'fft_size': 512},
            'cfar': {'guard_cells': 4, 'reference_cells': 16,
                     'pfa': 1e-6, 'method': 'CA-CFAR'},
            'estimation': {'range_resolution': 15.0, 'velocity_resolution': 1.0}
        }
        pipeline = TaskAPipeline(config)
        assert pipeline.pulse_compressor is not None
        assert pipeline.integrator is not None
        assert pipeline.detector is not None
        assert pipeline.estimator is not None

    def test_pipeline_small_signal(self):
        """小规模信号处理测试"""
        config = {
            'pulse_compression': {'bandwidth': 10e6, 'pulse_width': 10e-6,
                                  'sample_rate': 20e6, 'num_range_bins': 500},
            'coherent_integration': {'num_cpi': 32, 'fft_size': 64},
            'cfar': {'guard_cells': 2, 'reference_cells': 8,
                     'pfa': 1e-4, 'method': 'CA-CFAR'},
            'estimation': {'range_resolution': 15.0, 'velocity_resolution': 1.0}
        }
        pipeline = TaskAPipeline(config)
        signal = np.random.randn(32, 500) + 1j * np.random.randn(32, 500)
        results = pipeline.process(signal)
        assert 'num_targets' in results
        assert 'ranges' in results
        assert 'velocities' in results
        assert 'accelerations' in results

    def test_submission_format(self):
        """验证提交格式"""
        config = {
            'pulse_compression': {'bandwidth': 10e6, 'pulse_width': 10e-6,
                                  'sample_rate': 20e6, 'num_range_bins': 500},
            'coherent_integration': {'num_cpi': 32, 'fft_size': 64},
            'cfar': {'guard_cells': 2, 'reference_cells': 8,
                     'pfa': 1e-4, 'method': 'CA-CFAR'},
            'estimation': {'range_resolution': 15.0, 'velocity_resolution': 1.0}
        }
        pipeline = TaskAPipeline(config)
        results = {'num_targets': 3, 'ranges': [1000, 2000, 3000],
                   'velocities': [-100, 200, -50], 'accelerations': [-10, 5, -3]}
        df = pipeline.generate_submission(results)
        assert list(df.columns) == ['目序', '距', '速', '加度']
        assert len(df) == 3


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
