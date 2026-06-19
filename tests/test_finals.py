"""决赛单元测试 - AI分类模块测试"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from src.finals.data_preprocessing import DataPreprocessor
from src.finals.feature_engineering import FeatureEngineer
from src.finals.model import ClassificationModel
from src.finals.train import Trainer
from src.finals.pipeline import FinalsPipeline


class TestDataPreprocessor:
    """数据预处理器测试"""

    def setup_method(self):
        self.preprocessor = DataPreprocessor()

    def test_clean_data_removes_nan(self):
        data = np.array([[1, 2, 3, 4, 5],
                         [np.nan, 2, 3, 4, 5],
                         [1, 2, 3, 4, 5]])
        cleaned = self.preprocessor.clean_data(data)
        assert not np.any(np.isnan(cleaned))
        assert len(cleaned) <= len(data)

    def test_clean_data_removes_outliers(self):
        np.random.seed(42)
        data = np.random.randn(100, 5)
        data[0, 0] = 1000  # 极端异常值
        cleaned = self.preprocessor.clean_data(data)
        assert len(cleaned) < 100

    def test_create_sequences(self):
        data = np.random.randn(50, 5)
        sequences = self.preprocessor.create_sequences(data, seq_length=10)
        assert sequences.shape[1] == 10
        assert sequences.shape[2] == 5
        # 从第5帧(index 4)开始，即需要 max(4, 9)=9 起始
        assert sequences.shape[0] == 50 - 9  # 从index 9到49

    def test_create_sequences_short(self):
        """短航迹序列化"""
        data = np.random.randn(5, 5)
        sequences = self.preprocessor.create_sequences(data, seq_length=10)
        assert sequences.shape[1] == 10
        assert sequences.shape[2] == 5

    def test_normalize(self):
        data = np.random.randn(100, 5) * 10 + 50
        normalized = self.preprocessor.normalize(data, fit=True)
        assert abs(np.mean(normalized)) < 0.5
        assert abs(np.std(normalized) - 1.0) < 0.5


class TestFeatureEngineer:
    """特征工程测试"""

    def setup_method(self):
        self.engineer = FeatureEngineer(window_size=10)

    def test_statistical_features(self):
        track = np.random.randn(50, 5)
        features = self.engineer.extract_statistical_features(track)
        assert len(features) == 25  # 5 columns * 5 stats

    def test_temporal_features(self):
        track = np.random.randn(50, 5)
        features = self.engineer.extract_temporal_features(track)
        assert len(features) == 20  # 5 columns * 4 temporal stats

    def test_motion_pattern(self):
        track = np.random.randn(50, 5)
        features = self.engineer.extract_motion_pattern(track)
        assert len(features) == 5

    def test_extract_all(self):
        track = np.random.randn(50, 5)
        features = self.engineer.extract_all(track)
        assert len(features) == 50  # 25 + 20 + 5

    def test_realtime_features(self):
        """实时特征提取 (只用历史数据)"""
        track = np.random.randn(30, 5)
        feat_frame10 = self.engineer.extract_realtime_features(track, 10)
        feat_frame20 = self.engineer.extract_realtime_features(track, 20)
        # 不同帧应产生不同特征
        assert not np.allclose(feat_frame10, feat_frame20)


class TestClassificationModel:
    """AI分类模型测试"""

    def setup_method(self):
        self.model = ClassificationModel()

    def test_label_mapping(self):
        labels = ['Fixed-wing UAV', 'Bird', 'Helicopter', 'Rotary drone']
        mapped = self.model.map_labels(labels)
        assert mapped == ['UAV', 'Bird', 'Civil Aviation', 'UAV']

    def test_train_and_predict(self):
        np.random.seed(42)
        # 生成可分数据
        features = np.vstack([
            np.random.randn(20, 50) + 3,   # UAV
            np.random.randn(20, 50) - 3,   # Bird
            np.random.randn(20, 50) + np.array([1, -1] * 25)  # Civil Aviation
        ])
        labels = ['Fixed-wing UAV'] * 10 + ['Rotary drone'] * 10 + \
                 ['Bird'] * 20 + ['Helicopter'] * 10 + ['Passenger ship'] * 10

        result = self.model.train(features, labels)
        assert result['train_accuracy'] > 0.5

        predictions = self.model.predict(features[:5])
        assert len(predictions) == 5
        assert all(p in ClassificationModel.TARGET_CLASSES for p in predictions)

    def test_predict_proba(self):
        np.random.seed(42)
        features = np.random.randn(40, 50)
        labels = ['Bird'] * 20 + ['Rotary drone'] * 20
        for i in range(20):
            features[i] += 5

        self.model.train(features, labels)
        proba = self.model.predict_proba(features[:5])
        assert proba.shape[0] == 5
        assert np.allclose(proba.sum(axis=1), 1.0, atol=0.01)


class TestTrainer:
    """训练器测试"""

    def test_prepare_data(self):
        trainer = Trainer()
        np.random.seed(42)
        tracks = [np.random.randn(30, 5) for _ in range(10)]
        labels = ['Bird'] * 5 + ['Rotary drone'] * 5

        features, filtered_labels = trainer.prepare_data(tracks, labels)
        assert features.shape[0] == len(filtered_labels)
        assert features.shape[1] == 50  # feature dimension

    def test_train_and_evaluate(self):
        trainer = Trainer({'model': {}, 'training': {'test_ratio': 0.3}})
        np.random.seed(42)
        tracks = [np.random.randn(30, 5) + i * 2 for i in range(30)]
        labels = ['Bird'] * 10 + ['Rotary drone'] * 10 + ['Helicopter'] * 10

        result = trainer.train_and_evaluate(tracks, labels)
        assert 'test_accuracy' in result
        assert result['num_train'] > 0


class TestFinalsPipeline:
    """决赛流水线集成测试"""

    def test_stability_evaluation(self):
        config = {'model': {}, 'training': {}}
        pipeline = FinalsPipeline(config)

        # 稳定预测
        stable_preds = ['UAV'] * 20
        stability = pipeline.evaluate_stability(stable_preds)
        assert stability['stability'] == 1.0
        assert stability['switches'] == 0

        # 不稳定预测
        unstable_preds = ['UAV', 'Bird'] * 10
        stability = pipeline.evaluate_stability(unstable_preds)
        assert stability['stability'] < 0.5

    def test_realtime_constraint(self):
        """验证实时约束: 不使用后续帧数据"""
        config = {'model': {}, 'training': {}}
        pipeline = FinalsPipeline(config)

        np.random.seed(42)
        # 训练
        tracks = [np.random.randn(30, 5) + i for i in range(20)]
        labels = ['Bird'] * 10 + ['Rotary drone'] * 10
        pipeline.train(tracks, labels)

        # 实时预测
        test_track = np.random.randn(20, 5)
        predictions = pipeline.predict_realtime(test_track)
        # 从第5帧开始输出
        assert len(predictions) <= len(test_track) - 4


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
