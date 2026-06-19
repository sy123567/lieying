"""任务c处理流水线 - 航迹分类完整流程"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

from .feature_extraction import FeatureExtractor
from .classifier import TrackClassifier


class TaskCPipeline:
    """任务c完整处理流水线"""

    def __init__(self, config: dict):
        """
        初始化分类流水线

        Args:
            config: 任务c配置字典
        """
        feat_cfg = config.get('features', [])
        cls_cfg = config.get('classifier', {})

        self.feature_extractor = FeatureExtractor(
            feature_names=feat_cfg if feat_cfg else None
        )

        self.classifier = TrackClassifier(
            method=cls_cfg.get('method', 'random_forest'),
            n_estimators=cls_cfg.get('n_estimators', 200),
            max_depth=cls_cfg.get('max_depth', 15),
            random_state=cls_cfg.get('random_state', 42)
        )

    def train(self, tracks: List[np.ndarray], labels: List[str]) -> Dict:
        """
        训练分类模型

        Args:
            tracks: 航迹数据列表
            labels: 对应标签

        Returns:
            训练结果
        """
        # 特征提取
        features = self.feature_extractor.extract_batch(tracks)

        # 训练分类器
        train_result = self.classifier.train(features, labels)

        return {
            'num_samples': len(tracks),
            'num_features': features.shape[1],
            'training_result': train_result
        }

    def predict(self, tracks: List[np.ndarray]) -> List[str]:
        """
        预测航迹类别

        Args:
            tracks: 待分类航迹数据

        Returns:
            预测标签列表
        """
        features = self.feature_extractor.extract_batch(tracks)
        return self.classifier.predict(features)

    def process(self, train_tracks: List[np.ndarray], train_labels: List[str],
                test_tracks: Dict[str, np.ndarray]) -> Dict:
        """
        完整处理流程

        Args:
            train_tracks: 训练航迹
            train_labels: 训练标签
            test_tracks: 测试航迹字典 {name: data}

        Returns:
            处理结果
        """
        # 训练
        train_result = self.train(train_tracks, train_labels)

        # 预测
        test_names = sorted(test_tracks.keys(),
                            key=lambda x: int(x.split('_')[-1]))
        test_data = [test_tracks[name] for name in test_names]
        predictions = self.predict(test_data)

        return {
            'training': train_result,
            'predictions': dict(zip(test_names, predictions)),
            'submission': self.generate_submission(test_names, predictions)
        }

    def generate_submission(self, names: List[str],
                            predictions: List[str]) -> pd.DataFrame:
        """生成提交格式CSV"""
        df = pd.DataFrame({
            'name': names,
            'label': predictions
        })
        return df
