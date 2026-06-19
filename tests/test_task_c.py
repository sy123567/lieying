"""任务c单元测试 - 航迹分类模块测试"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from src.task_c.feature_extraction import FeatureExtractor
from src.task_c.classifier import TrackClassifier
from src.task_c.pipeline import TaskCPipeline


class TestFeatureExtractor:
    """特征提取器测试"""

    def setup_method(self):
        self.extractor = FeatureExtractor()

    def test_extract_single_track(self):
        # 模拟航迹: [A_m, E_m, R_m, SNR, V_m]
        track = np.random.randn(50, 5)
        features = self.extractor.extract(track)
        assert features is not None
        assert len(features) == 20  # 20个特征
        assert not np.any(np.isnan(features))

    def test_extract_short_track(self):
        """短航迹处理"""
        track = np.random.randn(1, 5)
        features = self.extractor.extract(track)
        assert len(features) == 20
        # 单点航迹特征应全为0
        assert np.allclose(features, 0)

    def test_extract_batch(self):
        tracks = [np.random.randn(np.random.randint(10, 100), 5) for _ in range(10)]
        features = self.extractor.extract_batch(tracks)
        assert features.shape == (10, 20)

    def test_feature_discrimination(self):
        """不同类型航迹特征应有区分度"""
        # 模拟鸟 (低速、小变化)
        bird = np.column_stack([
            np.random.randn(50) * 2,           # A_m
            np.random.randn(50) * 3,           # E_m (大俯仰变化)
            np.ones(50) * 2 + np.random.randn(50) * 0.1,  # R_m
            np.ones(50) * 20 + np.random.randn(50) * 2,   # SNR
            np.ones(50) * 3 + np.random.randn(50) * 1     # V_m (低速)
        ])

        # 模拟固定翼无人机 (中速、方位变化大)
        uav = np.column_stack([
            np.linspace(0, 30, 50) + np.random.randn(50) * 0.5,  # A_m (大方位变化)
            np.random.randn(50) * 0.5,         # E_m
            np.linspace(3, 5, 50),             # R_m
            np.ones(50) * 35 + np.random.randn(50) * 3,   # SNR
            np.ones(50) * 15 + np.random.randn(50) * 2    # V_m (中速)
        ])

        f_bird = self.extractor.extract(bird)
        f_uav = self.extractor.extract(uav)

        # 特征向量应该不同
        assert not np.allclose(f_bird, f_uav)
        # 速度特征应有明显差异
        assert abs(f_bird[0] - f_uav[0]) > 5  # mean_velocity


class TestTrackClassifier:
    """分类器测试"""

    def setup_method(self):
        self.classifier = TrackClassifier(method='random_forest', n_estimators=50)

    def test_train_and_predict(self):
        """训练和预测基本功能"""
        np.random.seed(42)
        n_samples = 100
        features = np.random.randn(n_samples, 20)
        # 给不同类别不同的特征偏移
        labels = []
        for i in range(n_samples):
            if i < 20:
                features[i] += 3
                labels.append('Bird')
            elif i < 40:
                features[i] -= 3
                labels.append('Fixed-wing UAV')
            elif i < 60:
                features[i, :10] += 2
                labels.append('Helicopter')
            elif i < 80:
                features[i, 10:] -= 2
                labels.append('Passenger ship')
            else:
                features[i] += np.array([1, -1] * 10)
                labels.append('Rotary drone')

        result = self.classifier.train(features, labels)
        assert result['cv_mean'] > 0.5  # 交叉验证应合理

        # 预测
        predictions = self.classifier.predict(features[:5])
        assert len(predictions) == 5
        assert all(p in TrackClassifier.CATEGORIES for p in predictions)

    def test_untrained_predict_raises(self):
        """未训练时预测应抛异常"""
        with pytest.raises(RuntimeError):
            self.classifier.predict(np.random.randn(5, 20))

    def test_evaluate(self):
        """评估功能测试"""
        np.random.seed(42)
        features = np.random.randn(60, 20)
        labels = ['Bird'] * 20 + ['Fixed-wing UAV'] * 20 + ['Helicopter'] * 20
        for i in range(20):
            features[i] += 5
        for i in range(20, 40):
            features[i] -= 5

        self.classifier.train(features, labels)
        eval_result = self.classifier.evaluate(features[:10], labels[:10])
        assert 'accuracy' in eval_result
        assert 'confusion_matrix' in eval_result


class TestTaskCPipeline:
    """任务c流水线集成测试"""

    def test_full_pipeline(self):
        """完整流水线测试"""
        config = {
            'features': [],
            'classifier': {'method': 'random_forest', 'n_estimators': 50,
                           'max_depth': 10, 'random_state': 42}
        }
        pipeline = TaskCPipeline(config)

        # 模拟训练数据
        np.random.seed(42)
        train_tracks = []
        train_labels = []
        categories = ['Bird', 'Fixed-wing UAV', 'Helicopter',
                      'Passenger ship', 'Rotary drone', 'Speedboat']

        for cat_idx, cat in enumerate(categories):
            for _ in range(10):
                n_points = np.random.randint(20, 100)
                track = np.random.randn(n_points, 5) + cat_idx * 2
                train_tracks.append(track)
                train_labels.append(cat)

        # 测试数据
        test_tracks = {}
        for i in range(5):
            test_tracks[f'test_data_{i+1}'] = np.random.randn(30, 5)

        # 执行
        results = pipeline.process(train_tracks, train_labels, test_tracks)

        assert 'training' in results
        assert 'predictions' in results
        assert 'submission' in results
        assert len(results['predictions']) == 5

    def test_submission_format(self):
        """验证提交格式"""
        config = {
            'features': [],
            'classifier': {'method': 'random_forest', 'n_estimators': 20,
                           'max_depth': 5, 'random_state': 42}
        }
        pipeline = TaskCPipeline(config)

        np.random.seed(42)
        train_tracks = [np.random.randn(30, 5) + i for i in range(30)]
        train_labels = ['Bird'] * 10 + ['Helicopter'] * 10 + ['Rotary drone'] * 10

        pipeline.train(train_tracks, train_labels)

        names = ['test_data_1', 'test_data_2']
        predictions = ['Bird', 'Helicopter']
        submission = pipeline.generate_submission(names, predictions)
        assert list(submission.columns) == ['name', 'label']
        assert len(submission) == 2


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
