"""任务b单元测试 - 目标跟踪与航迹生成模块测试"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

from src.task_b.kalman_filter import KalmanTracker
from src.task_b.data_association import DataAssociator
from src.task_b.track_management import TrackManager, Track
from src.task_b.pipeline import TaskBPipeline


class TestKalmanTracker:
    """卡尔曼滤波器测试"""

    def setup_method(self):
        self.tracker = KalmanTracker(process_noise=1.0, measurement_noise=10.0)

    def test_initialization(self):
        measurement = np.array([1000.0, 45.0, -2.0])
        self.tracker.initialize(measurement)
        assert np.allclose(self.tracker.x[:3], measurement)
        assert np.allclose(self.tracker.x[3:], 0)

    def test_predict(self):
        self.tracker.initialize(np.array([1000.0, 45.0, -2.0]))
        state, _ = self.tracker.predict()
        # 初速度为0，预测位置不变
        assert np.allclose(state[:3], [1000.0, 45.0, -2.0], atol=0.1)

    def test_update_convergence(self):
        """验证滤波器在固定目标上收敛"""
        self.tracker.initialize(np.array([1000.0, 45.0, -2.0]))
        true_pos = np.array([1050.0, 46.0, -1.5])

        for _ in range(20):
            self.tracker.predict()
            noisy_meas = true_pos + np.random.randn(3) * 2
            self.tracker.update(noisy_meas)

        # 应该收敛到真实位置附近
        assert np.allclose(self.tracker.x[:3], true_pos, atol=10)

    def test_mahalanobis_distance(self):
        self.tracker.initialize(np.array([1000.0, 45.0, -2.0]))
        self.tracker.predict()

        # 近距观测 -> 小马氏距离
        near_meas = np.array([1005.0, 45.1, -2.1])
        d_near = self.tracker.mahalanobis_distance(near_meas)

        # 远距观测 -> 大马氏距离
        far_meas = np.array([2000.0, 90.0, 10.0])
        d_far = self.tracker.mahalanobis_distance(far_meas)

        assert d_near < d_far

    def test_moving_target(self):
        """验证对匀速运动目标的跟踪"""
        self.tracker.initialize(np.array([1000.0, 45.0, -2.0]))

        # 模拟匀速运动目标
        velocity = np.array([10.0, 0.5, 0.1])
        pos = np.array([1000.0, 45.0, -2.0])

        for t in range(30):
            pos = pos + velocity
            self.tracker.predict(dt=1.0)
            noisy_meas = pos + np.random.randn(3) * 1.0
            self.tracker.update(noisy_meas)

        # 位置应该接近真实值
        assert np.allclose(self.tracker.x[:3], pos, atol=20)


class TestDataAssociator:
    """数据关联器测试"""

    def setup_method(self):
        self.associator = DataAssociator(gate_threshold=50.0)

    def test_empty_input(self):
        assoc, unassoc_t, unassoc_m = self.associator.associate([], np.array([]))
        assert len(assoc) == 0

    def test_single_track_single_measurement(self):
        tracker = KalmanTracker()
        tracker.initialize(np.array([1000.0, 45.0, -2.0]))
        tracker.predict()

        measurements = np.array([[1005.0, 45.1, -2.1]])
        assoc, unassoc_t, unassoc_m = self.associator.associate(
            [tracker], measurements
        )
        assert 0 in assoc
        assert assoc[0] == 0

    def test_unassociated_measurement(self):
        tracker = KalmanTracker()
        tracker.initialize(np.array([1000.0, 45.0, -2.0]))
        tracker.predict()

        # 观测远离航迹
        measurements = np.array([[5000.0, 90.0, 10.0]])
        assoc, unassoc_t, unassoc_m = self.associator.associate(
            [tracker], measurements
        )
        assert len(assoc) == 0
        assert 0 in unassoc_t
        assert 0 in unassoc_m

    def test_multiple_associations(self):
        """多航迹多观测关联"""
        trackers = []
        for pos in [[1000, 45, -2], [2000, 60, -1], [3000, 30, -3]]:
            t = KalmanTracker()
            t.initialize(np.array(pos, dtype=float))
            t.predict()
            trackers.append(t)

        measurements = np.array([
            [1002, 45.05, -2.02],
            [2003, 60.1, -1.05],
            [3001, 30.02, -3.01]
        ], dtype=float)

        assoc, unassoc_t, unassoc_m = self.associator.associate(
            trackers, measurements
        )
        assert len(assoc) == 3


class TestTrackManager:
    """航迹管理器测试"""

    def setup_method(self):
        self.manager = TrackManager(
            init_threshold=3, delete_threshold=3,
            min_track_length=5, gate_threshold=50.0
        )

    def test_track_creation(self):
        measurements = np.array([[1000.0, 45.0, -2.0]])
        self.manager.process_frame(measurements, 1.0)
        assert len(self.manager.tracks) == 1
        assert self.manager.tracks[0].state == "tentative"

    def test_track_confirmation(self):
        """航迹确认逻辑测试"""
        for t in range(5):
            measurements = np.array([[1000.0 + t * 10, 45.0 + t * 0.1, -2.0]])
            self.manager.process_frame(measurements, float(t))

        confirmed = [t for t in self.manager.tracks if t.state == "confirmed"]
        assert len(confirmed) >= 1

    def test_track_deletion(self):
        """航迹删除逻辑测试"""
        # 先创建航迹
        for t in range(3):
            measurements = np.array([[1000.0, 45.0, -2.0]])
            self.manager.process_frame(measurements, float(t))

        # 连续丢失
        for t in range(3, 10):
            self.manager.process_frame(np.array([]).reshape(0, 3), float(t))

        deleted = [t for t in self.manager.tracks if t.state == "deleted"]
        assert len(deleted) >= 1

    def test_submission_format(self):
        """验证提交格式"""
        # 模拟足够长的航迹
        for t in range(20):
            measurements = np.array([[1000.0 + t * 5, 45.0 + t * 0.05, -2.0]])
            self.manager.process_frame(measurements, float(t * 1000))

        submission = self.manager.generate_submission()
        assert '航迹批号' in submission.columns or len(submission) == 0


class TestTaskBPipeline:
    """任务b流水线集成测试"""

    def test_preprocess(self):
        """数据预处理测试"""
        config = {
            'association': {'gate_threshold': 50.0},
            'track_management': {'init_threshold': 3, 'delete_threshold': 5,
                                 'min_track_length': 5}
        }
        pipeline = TaskBPipeline(config)

        # 模拟点迹数据
        cols = ['工/测', '时', 'fpga时', '机方角', '俯波中角',
                '跟航号', 'CPI计', '周计', '点距', '点方',
                '点俯', '点速', '和强', '方强', '俯强',
                '方差比', '俯差比', '波模', '点多勒志',
                '多勒底', '距基', '航角', '纵角', '横角']
        data = []
        for i in range(50):
            row = ['搜', '2025-01-01', 1000 + i * 100, 76.5, -2.5, 0,
                   10000 + i, 100 + i, 3000 + i * 10, 76.0 + i * 0.1,
                   -2.0, i * 0.5, 1000, 200, 500,
                   0.5, 0.3, '长冲', '有', 100, 50, 0, 0, 0]
            data.append(row)
        df = pd.DataFrame(data, columns=cols)

        processed = pipeline.preprocess_data(df)
        assert 'fpga_time' in processed.columns
        assert 'range' in processed.columns
        assert len(processed) > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
