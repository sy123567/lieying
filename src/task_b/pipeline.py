"""任务b处理流水线 - 点迹关联与航迹生成"""

import numpy as np
import pandas as pd
from typing import Dict

from .track_management import TrackManager


class TaskBPipeline:
    """任务b完整处理流水线"""

    def __init__(self, config: dict):
        """
        初始化处理流水线

        Args:
            config: 任务b配置字典
        """
        assoc_cfg = config.get('association', {})
        track_cfg = config.get('track_management', {})

        self.track_manager = TrackManager(
            init_threshold=track_cfg.get('init_threshold', 3),
            delete_threshold=track_cfg.get('delete_threshold', 5),
            min_track_length=track_cfg.get('min_track_length', 15),
            gate_threshold=assoc_cfg.get('gate_threshold', 50.0)
        )

    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        预处理原始点迹数据

        Args:
            df: 原始数据DataFrame

        Returns:
            预处理后的DataFrame
        """
        # 提取关键列
        cols = df.columns.tolist()

        # 按FPGA时间排序
        fpga_col = cols[2]  # fpga时间列
        range_col = cols[8]  # 点迹距离
        az_col = cols[9]     # 点迹方位
        el_col = cols[10]    # 点迹俯仰

        processed = pd.DataFrame({
            'fpga_time': pd.to_numeric(df.iloc[:, 2], errors='coerce'),
            'range': pd.to_numeric(df.iloc[:, 8], errors='coerce'),
            'azimuth': pd.to_numeric(df.iloc[:, 9], errors='coerce'),
            'elevation': pd.to_numeric(df.iloc[:, 10], errors='coerce'),
            'velocity': pd.to_numeric(df.iloc[:, 11], errors='coerce'),
        })

        # 去除异常值
        processed = processed.dropna()
        processed = processed.sort_values('fpga_time').reset_index(drop=True)

        return processed

    def process(self, df: pd.DataFrame) -> Dict:
        """
        执行完整航迹处理流程

        Args:
            df: 原始点迹DataFrame

        Returns:
            处理结果字典
        """
        # Step 1: 数据预处理
        processed = self.preprocess_data(df)

        # Step 2: 按时间帧分组
        frames = self._group_by_frame(processed)

        # Step 3: 逐帧处理
        for frame_time, frame_data in frames:
            measurements = frame_data[['range', 'azimuth', 'elevation']].values
            self.track_manager.process_frame(measurements, frame_time)

        # Step 4: 收集结果
        confirmed_tracks = self.track_manager.get_all_confirmed_tracks()

        return {
            'num_tracks': len(confirmed_tracks),
            'tracks': confirmed_tracks,
            'submission': self.track_manager.generate_submission()
        }

    def _group_by_frame(self, df: pd.DataFrame):
        """
        将数据按时间帧分组

        使用FPGA时间的量化将连续观测分组为帧
        """
        fpga_times = df['fpga_time'].values
        if len(fpga_times) == 0:
            return []

        # 使用时间差分来识别帧边界
        time_diffs = np.diff(fpga_times)
        median_diff = np.median(time_diffs[time_diffs > 0]) if np.any(time_diffs > 0) else 1

        # 帧间隔阈值 (大于中值的2倍认为是新帧)
        frame_threshold = max(median_diff * 0.5, 1)

        frames = []
        frame_start = 0

        for i in range(1, len(fpga_times)):
            if fpga_times[i] - fpga_times[i - 1] > frame_threshold:
                frame_data = df.iloc[frame_start:i]
                frame_time = float(fpga_times[frame_start])
                frames.append((frame_time, frame_data))
                frame_start = i

        # 最后一帧
        if frame_start < len(fpga_times):
            frame_data = df.iloc[frame_start:]
            frame_time = float(fpga_times[frame_start])
            frames.append((frame_time, frame_data))

        return frames

    def generate_submission(self, dataset_name: str = "A") -> pd.DataFrame:
        """生成标准提交格式"""
        submission = self.track_manager.generate_submission()
        # 重命名列匹配要求的格式
        submission.columns = ['航批', 'fpga时', '距', '方', '俯']
        return submission
