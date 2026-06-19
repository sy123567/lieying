"""脉冲压缩模块 - 匹配滤波实现距离压缩"""

import numpy as np
from scipy import signal as sp_signal


class PulseCompressor:
    """脉冲压缩处理器 - 基于匹配滤波的距离压缩"""

    def __init__(self, bandwidth: float = 10.0e6, pulse_width: float = 10.0e-6,
                 sample_rate: float = 20.0e6):
        """
        初始化脉冲压缩器

        Args:
            bandwidth: 信号带宽 (Hz)
            pulse_width: 脉冲宽度 (s)
            sample_rate: 采样率 (Hz)
        """
        self.bandwidth = bandwidth
        self.pulse_width = pulse_width
        self.sample_rate = sample_rate
        self.chirp_rate = bandwidth / pulse_width
        self._reference_signal = None

    def generate_reference(self, num_samples: int = None) -> np.ndarray:
        """
        生成参考信号 (线性调频LFM脉冲)

        Args:
            num_samples: 参考信号采样点数

        Returns:
            参考信号复数数组
        """
        if num_samples is None:
            num_samples = int(self.pulse_width * self.sample_rate)

        t = np.arange(num_samples) / self.sample_rate
        t_centered = t - self.pulse_width / 2
        ref = np.exp(1j * np.pi * self.chirp_rate * t_centered ** 2)
        self._reference_signal = ref
        return ref

    def compress(self, signal_data: np.ndarray) -> np.ndarray:
        """
        执行脉冲压缩 (频域匹配滤波)

        Args:
            signal_data: 输入信号, shape=(num_pulses, num_range_bins)

        Returns:
            脉冲压缩后的信号, shape=(num_pulses, num_range_bins)
        """
        num_pulses, num_range_bins = signal_data.shape

        if self._reference_signal is None:
            self.generate_reference()

        ref = self._reference_signal
        ref_padded = np.zeros(num_range_bins, dtype=complex)
        ref_padded[:len(ref)] = ref

        # 频域匹配滤波
        ref_fft = np.fft.fft(ref_padded)
        ref_matched = np.conj(ref_fft)

        compressed = np.zeros_like(signal_data)
        for i in range(num_pulses):
            sig_fft = np.fft.fft(signal_data[i, :])
            compressed[i, :] = np.fft.ifft(sig_fft * ref_matched)

        return compressed

    def get_range_resolution(self) -> float:
        """获取距离分辨率 (m)"""
        c = 3.0e8  # 光速
        return c / (2 * self.bandwidth)
