"""决赛训练模块 - 模型训练与评估流程"""

import numpy as np
from typing import Dict, List, Tuple
from sklearn.model_selection import train_test_split

from .feature_engineering import FeatureEngineer
from .data_preprocessing import DataPreprocessor
from .model import ClassificationModel


class Trainer:
    """模型训练器"""

    def __init__(self, config: dict = None):
        """
        初始化训练器

        Args:
            config: 训练配置
        """
        config = config or {}
        model_cfg = config.get('model', {})
        train_cfg = config.get('training', {})

        self.preprocessor = DataPreprocessor()
        self.feature_engineer = FeatureEngineer(
            window_size=model_cfg.get('sequence_length', 10)
        )
        self.model = ClassificationModel(
            hidden_layers=model_cfg.get('hidden_layers', [128, 64, 32])
        )

        self.train_ratio = train_cfg.get('train_ratio', 0.8)
        self.val_ratio = train_cfg.get('val_ratio', 0.1)
        self.test_ratio = train_cfg.get('test_ratio', 0.1)

    def prepare_data(self, tracks: List[np.ndarray],
                     labels: List[str]) -> Tuple[np.ndarray, List[str]]:
        """
        准备训练数据

        Args:
            tracks: 原始航迹数据列表
            labels: 对应标签

        Returns:
            (features, labels): 特征矩阵和标签
        """
        all_features = []
        all_labels = []

        for track, label in zip(tracks, labels):
            cleaned = self.preprocessor.clean_data(track)
            if len(cleaned) < 5:
                continue
            features = self.feature_engineer.extract_all(cleaned)
            all_features.append(features)
            all_labels.append(label)

        return np.array(all_features), all_labels

    def train_and_evaluate(self, tracks: List[np.ndarray],
                           labels: List[str]) -> Dict:
        """
        训练并评估模型

        Args:
            tracks: 航迹数据
            labels: 标签

        Returns:
            训练与评估结果
        """
        # 准备数据
        features, filtered_labels = self.prepare_data(tracks, labels)

        if len(features) == 0:
            return {'error': '无有效训练数据'}

        # 划分数据集
        X_train, X_test, y_train, y_test = train_test_split(
            features, filtered_labels,
            test_size=self.test_ratio,
            random_state=42,
            stratify=filtered_labels
        )

        # 训练
        train_result = self.model.train(X_train, y_train)

        # 测试集评估
        test_predictions = self.model.predict(X_test)
        mapped_true = self.model.map_labels(y_test)
        accuracy = sum(1 for p, t in zip(test_predictions, mapped_true) if p == t) / len(y_test)

        return {
            'train_result': train_result,
            'test_accuracy': float(accuracy),
            'num_train': len(X_train),
            'num_test': len(X_test),
            'feature_dim': features.shape[1]
        }

    def predict_tracks(self, tracks: List[np.ndarray]) -> List[str]:
        """预测航迹类别"""
        features_list = []
        for track in tracks:
            cleaned = self.preprocessor.clean_data(track)
            if len(cleaned) < 2:
                cleaned = track
            features = self.feature_engineer.extract_all(cleaned)
            features_list.append(features)

        features = np.array(features_list)
        return self.model.predict(features)
