"""航迹管理模块 - 航迹起始、维持、终止"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from .kalman_filter import KalmanTracker
from .data_association import DataAssociator


class Track:
    """单条航迹"""

    def __init__(self, track_id: int, initial_measurement: np.ndarray,
                 initial_time: float):
        self.track_id = track_id
        self.tracker = KalmanTracker()
        self.tracker.initialize(initial_measurement)
        self.history = [(initial_time, initial_measurement.copy())]
        self.miss_count = 0
        self.hit_count = 1
        self.confirmed = False
        self.state = "tentative"  # tentative / confirmed / deleted

    def predict(self, dt: float = 1.0):
        self.tracker.predict(dt)

    def update(self, measurement: np.ndarray, time: float):
        self.tracker.update(measurement)
        self.history.append((time, measurement.copy()))
        self.miss_count = 0
        self.hit_count += 1

    def mark_missed(self):
        self.miss_count += 1


class TrackManager:
    """航迹管理器"""

    def __init__(self, init_threshold: int = 3, delete_threshold: int = 5,
                 min_track_length: int = 15, gate_threshold: float = 50.0):
        """
        初始化航迹管理器

        Args:
            init_threshold: 起始确认帧数 (M/N逻辑)
            delete_threshold: 终止丢失帧数
            min_track_length: 最短航迹长度
            gate_threshold: 关联门限
        """
        self.init_threshold = init_threshold
        self.delete_threshold = delete_threshold
        self.min_track_length = min_track_length
        self.associator = DataAssociator(gate_threshold=gate_threshold)

        self.tracks: List[Track] = []
        self.next_id = 1
        self.confirmed_tracks: List[Track] = []

    def process_frame(self, measurements: np.ndarray, frame_time: float):
        """
        处理单帧观测数据

        Args:
            measurements: 当前帧观测值, shape=(num_meas, 3) [range, azimuth, elevation]
            frame_time: 当前帧时间戳
        """
        # Step 1: 预测所有航迹
        active_tracks = [t for t in self.tracks if t.state != "deleted"]
        trackers = [t.tracker for t in active_tracks]

        for track in active_tracks:
            track.predict()

        # Step 2: 数据关联
        associations, unassoc_tracks, unassoc_meas = self.associator.associate(
            trackers, measurements
        )

        # Step 3: 更新已关联的航迹
        for track_idx, meas_idx in associations.items():
            active_tracks[track_idx].update(measurements[meas_idx], frame_time)

        # Step 4: 处理未关联的航迹 (丢失)
        for track_idx in unassoc_tracks:
            active_tracks[track_idx].mark_missed()

        # Step 5: 对未关联的观测起始新航迹
        for meas_idx in unassoc_meas:
            new_track = Track(self.next_id, measurements[meas_idx], frame_time)
            self.tracks.append(new_track)
            self.next_id += 1

        # Step 6: 航迹状态管理
        self._manage_tracks()

    def _manage_tracks(self):
        """管理航迹状态转换"""
        for track in self.tracks:
            if track.state == "deleted":
                continue

            # 确认逻辑
            if track.state == "tentative":
                if track.hit_count >= self.init_threshold:
                    track.state = "confirmed"
                    track.confirmed = True
                elif track.miss_count >= 2:
                    track.state = "deleted"

            # 删除逻辑
            elif track.state == "confirmed":
                if track.miss_count >= self.delete_threshold:
                    track.state = "deleted"
                    if len(track.history) >= self.min_track_length:
                        self.confirmed_tracks.append(track)

    def get_active_tracks(self) -> List[Track]:
        """获取当前活跃航迹"""
        return [t for t in self.tracks if t.state == "confirmed"]

    def get_all_confirmed_tracks(self) -> List[Track]:
        """获取所有已确认的航迹 (包括已终止的)"""
        active_confirmed = [t for t in self.tracks
                            if t.state == "confirmed" and
                            len(t.history) >= self.min_track_length]
        return self.confirmed_tracks + active_confirmed

    def generate_submission(self) -> pd.DataFrame:
        """生成提交格式的航迹数据"""
        all_tracks = self.get_all_confirmed_tracks()
        rows = []

        for track in all_tracks:
            for time, meas in track.history:
                rows.append({
                    '航迹批号': track.track_id,
                    'fpga时间': int(time),
                    '距离': round(meas[0], 1),
                    '方位': round(meas[1], 2),
                    '俯仰': round(meas[2], 2)
                })

        df = pd.DataFrame(rows, columns=['航迹批号', 'fpga时间', '距离', '方位', '俯仰'])
        return df
