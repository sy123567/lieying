"""相参积累模块 - MTD/FFT实现多普勒处理

原理说明:
    相参积累(MTD)通过对慢时间维做FFT，将目标的多普勒频移转换为
    频谱峰值，实现目标的相参积累增益。
    
    积累增益: G_coherent = 10*log10(N) dB
    其中 N 为CPI内脉冲数。
    
    输出为距离-多普勒(R-D)二维图，横轴为距离单元，纵轴为多普勒单元。
    通过加窗函数(Hamming/Hanning/Blackman)抑制频谱泄漏和旁瓣。
"""

import numpy as np


class CoherentIntegrator:
    """相参积累处理器 - 基于FFT的动目标检测(MTD)"""

    def __init__(self, num_cpi: int = 300, fft_size: int = 512):
        """
        初始化相参积累器

        Args:
            num_cpi: CPI内脉冲数
            fft_size: 多普勒FFT点数
        """
        self.num_cpi = num_cpi
        self.fft_size = fft_size

    def integrate(self, compressed_signal: np.ndarray,
                  window: str = "hamming") -> np.ndarray:
        """
        执行相参积累 (慢时间维FFT)

        Args:
            compressed_signal: 脉冲压缩后的信号, shape=(num_pulses, num_range_bins)
            window: 窗函数类型

        Returns:
            距离-多普勒图, shape=(fft_size, num_range_bins)
        """
        num_pulses, num_range_bins = compressed_signal.shape

        # 加窗函数抑制频谱泄漏，降低多普勒旁瓣电平
        # Hamming窗: 旁瓣约-42dB, 主瓣宽度适中
        if window == "hamming":
            win = np.hamming(num_pulses)
        elif window == "hanning":
            win = np.hanning(num_pulses)
        elif window == "blackman":
            win = np.blackman(num_pulses)
        else:
            win = np.ones(num_pulses)

        # 沿慢时间维(脉冲维)加窗
        windowed = compressed_signal * win[:, np.newaxis]

        # 慢时间维FFT: 将目标回波的相位变化转换为多普勒频移
        # fftshift将零频移到中心，使负多普勒在左，正多普勒在右
        rd_map = np.fft.fftshift(
            np.fft.fft(windowed, n=self.fft_size, axis=0), axes=0
        )

        return rd_map

    def get_rd_magnitude(self, rd_map: np.ndarray) -> np.ndarray:
        """获取距离-多普勒图幅度"""
        return np.abs(rd_map)

    def get_rd_power(self, rd_map: np.ndarray) -> np.ndarray:
        """获取距离-多普勒图功率"""
        return np.abs(rd_map) ** 2
