"""集成测试 - 使用真实数据的端到端测试"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

from src.utils.data_loader import DataLoader
from src.utils.evaluation import Evaluator
from src.task_c.pipeline import TaskCPipeline
from src.finals.pipeline import FinalsPipeline


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestDataLoader:
    """数据加载器集成测试"""

    def setup_method(self):
        self.loader = DataLoader(base_dir=BASE_DIR)

    def test_load_task_a_signal(self):
        signal = self.loader.load_task_a_signal()
        assert signal.shape == (300, 8000)
        assert signal.dtype == complex

    def test_load_task_b_track_a(self):
        df = self.loader.load_task_b_track("A")
        assert len(df) > 7000
        assert df.shape[1] == 24

    def test_load_task_b_track_b(self):
        df = self.loader.load_task_b_track("B")
        assert len(df) > 2000
        assert df.shape[1] == 24

    def test_load_task_c_train(self):
        tracks, labels = self.loader.load_task_c_train()
        assert len(tracks) > 50
        assert len(labels) == len(tracks)
        # 验证类别
        unique_labels = set(labels)
        assert 'Bird' in unique_labels
        assert 'Rotary drone' in unique_labels

    def test_load_task_c_test(self):
        test_data = self.loader.load_task_c_test()
        assert len(test_data) == 18  # 18个测试样本
        for name, data in test_data.items():
            assert data.shape[1] == 5  # 5个特征


class TestEvaluator:
    """评估器测试"""

    def test_task_a_scoring(self):
        predicted = {
            'num_targets': 3,
            'ranges': [1000, 2000, 3000],
            'velocities': [-100, 200, -50],
            'accelerations': [-10, 5, -3]
        }
        ground_truth = {
            'num_targets': 3,
            'ranges': [1010, 2020, 3030],
            'velocities': [-101, 201, -51],
            'accelerations': [-10.2, 5.1, -3.1]
        }
        scores = Evaluator.evaluate_task_a(predicted, ground_truth)
        assert 'total' in scores
        assert scores['num_targets'] == 100

    def test_task_c_scoring(self):
        predicted = ['Bird', 'UAV', 'Helicopter', 'Bird', 'Speedboat']
        ground_truth = ['Bird', 'UAV', 'Helicopter', 'Speedboat', 'Speedboat']
        result = Evaluator.evaluate_task_c(predicted, ground_truth)
        assert result['accuracy'] == pytest.approx(0.8)
        assert result['correct'] == 4

    def test_preliminary_score(self):
        score = Evaluator.compute_preliminary_score(90, 85, 80)
        expected = 90 * 0.30 + 85 * 0.60 + 80 * 0.10
        assert score == pytest.approx(expected)


class TestTaskCIntegration:
    """任务c真实数据集成测试"""

    def test_classification_with_real_data(self):
        """使用真实数据测试分类"""
        loader = DataLoader(base_dir=BASE_DIR)
        train_tracks, train_labels = loader.load_task_c_train()
        test_tracks = loader.load_task_c_test()

        config = {
            'features': [],
            'classifier': {'method': 'random_forest', 'n_estimators': 100,
                           'max_depth': 15, 'random_state': 42}
        }
        pipeline = TaskCPipeline(config)
        results = pipeline.process(train_tracks, train_labels, test_tracks)

        # 验证输出格式
        assert results['submission'] is not None
        assert len(results['submission']) == 18
        assert 'name' in results['submission'].columns
        assert 'label' in results['submission'].columns

        # 验证所有预测都在有效类别中
        valid_labels = ['Bird', 'Fixed-wing UAV', 'Helicopter',
                        'Passenger ship', 'Rotary drone', 'Speedboat']
        for label in results['submission']['label']:
            assert label in valid_labels

        # 训练准确率应该合理
        cv_mean = results['training']['training_result']['cv_mean']
        print(f"交叉验证准确率: {cv_mean:.4f}")
        assert cv_mean > 0.3  # 至少比随机猜好


class TestFinalsIntegration:
    """决赛真实数据集成测试"""

    def test_finals_with_real_data(self):
        """使用真实数据测试决赛AI分类"""
        loader = DataLoader(base_dir=BASE_DIR)
        train_tracks, train_labels = loader.load_task_c_train()
        test_tracks = loader.load_task_c_test()

        config = {
            'model': {'sequence_length': 10, 'hidden_layers': [64, 32]},
            'training': {'test_ratio': 0.2}
        }
        pipeline = FinalsPipeline(config)

        # 训练
        train_result = pipeline.train(train_tracks, train_labels)
        assert 'test_accuracy' in train_result
        print(f"决赛模型测试准确率: {train_result['test_accuracy']:.4f}")

        # 实时预测
        first_test_name = sorted(test_tracks.keys())[0]
        predictions = pipeline.predict_realtime(test_tracks[first_test_name])
        assert len(predictions) > 0

        # 稳定性评估
        stability = pipeline.evaluate_stability(predictions)
        print(f"分类稳定性: {stability['stability']:.4f}")
        assert stability['stability'] >= 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
