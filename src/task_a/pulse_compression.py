"""脉冲压缩模块 - 匹配滤波实现距离压缩

原理说明:
    线性调频(LFM)脉冲压缩通过匹配滤波将宽脉冲压缩为窄脉冲，
    在不降低发射能量的前提下提高距离分辨率。
    
    匹配滤波器的传递函数为发射信号的复共轭翻转:
        H_matched(f) = conj(S(f))
    
    距离分辨率: delta_R = c / (2 * B)
    其中 B 为信号带宽, c 为光速。
    
    处理增益(脉冲压缩比): G = B * T
    其中 T 为脉冲宽度。
"""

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
        self.bandwidth = float(bandwidth)
        self.pulse_width = float(pulse_width)
        self.sample_rate = float(sample_rate)
        self.chirp_rate = self.bandwidth / self.pulse_width
        self._reference_signal = None

    def generate_reference(self, num_samples: int = None) -> np.ndarray:
        """
        生成参考信号 (线性调频LFM脉冲)

        LFM信号表达式: s(t) = exp(j * pi * mu * t^2)
        其中 mu = B/T 为调频斜率

        Args:
            num_samples: 参考信号采样点数，默认为 pulse_width * sample_rate

        Returns:
            参考信号复数数组, length = num_samples
        """
        if num_samples is None:
            num_samples = int(self.pulse_width * self.sample_rate)

        # 生成时间轴，以脉冲中心为零点
        t = np.arange(num_samples) / self.sample_rate
        t_centered = t - self.pulse_width / 2

        # LFM信号: s(t) = exp(j*pi*mu*t^2), mu为调频斜率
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
        # 零填充参考信号至与回波信号等长，保证频域相乘维度一致
        ref_padded = np.zeros(num_range_bins, dtype=complex)
        ref_padded[:len(ref)] = ref

        # 匹配滤波: H(f) = conj(FFT(ref))
        # 输出 = IFFT(FFT(echo) * conj(FFT(ref)))
        ref_fft = np.fft.fft(ref_padded)
        ref_matched = np.conj(ref_fft)  # 匹配滤波器频域响应

        # 逐脉冲执行频域脉冲压缩
        compressed = np.zeros_like(signal_data)
        for i in range(num_pulses):
            sig_fft = np.fft.fft(signal_data[i, :])
            # 频域相乘 = 时域卷积, 实现匹配滤波
            compressed[i, :] = np.fft.ifft(sig_fft * ref_matched)

        return compressed

    def get_range_resolution(self) -> float:
        """获取距离分辨率 (m)"""
        c = 3.0e8  # 光速
        return c / (2 * self.bandwidth)
