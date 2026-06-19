"""决赛完整处理流水线"""

import numpy as np
import pandas as pd
from typing import Dict, List

from .train import Trainer
from .feature_engineering import FeatureEngineer
from .data_preprocessing import DataPreprocessor


class FinalsPipeline:
    """决赛AI分类完整流水线"""

    def __init__(self, config: dict):
        """
        初始化

        Args:
            config: 决赛配置字典
        """
        self.config = config
        self.trainer = Trainer(config)
        self.preprocessor = DataPreprocessor()
        self.feature_engineer = FeatureEngineer()

    def train(self, tracks: List[np.ndarray], labels: List[str]) -> Dict:
        """训练模型"""
        return self.trainer.train_and_evaluate(tracks, labels)

    def predict_realtime(self, track_data: np.ndarray) -> List[str]:
        """
        实时逐帧分类 (从第5帧开始)

        要求: 禁止使用后续帧数据

        Args:
            track_data: 完整航迹数据

        Returns:
            从第5帧开始的逐帧分类结果
        """
        cleaned = self.preprocessor.clean_data(track_data)
        predictions = []

        # 从第5帧(index 4)开始输出
        for frame_idx in range(4, len(cleaned)):
            available_data = cleaned[:frame_idx + 1]
            features = self.feature_engineer.extract_all(available_data)
            pred = self.trainer.model.predict(features.reshape(1, -1))
            predictions.append(pred[0])

        return predictions

    def evaluate_stability(self, predictions: List[str]) -> Dict:
        """
        评估分类稳定性 (决赛指标)

        分类结果要稳定为某一类，不能在多类间摇摆

        Returns:
            稳定性指标
        """
        if not predictions:
            return {'stability': 0.0, 'switches': 0}

        switches = sum(1 for i in range(1, len(predictions))
                       if predictions[i] != predictions[i - 1])
        stability = 1.0 - switches / max(len(predictions) - 1, 1)

        # 最终类别 (众数)
        from collections import Counter
        final_class = Counter(predictions).most_common(1)[0][0]

        return {
            'stability': stability,
            'switches': switches,
            'total_frames': len(predictions),
            'final_class': final_class
        }

    def process(self, train_tracks: List[np.ndarray], train_labels: List[str],
                test_tracks: Dict[str, np.ndarray]) -> Dict:
        """
        完整处理流程

        Args:
            train_tracks: 训练数据
            train_labels: 训练标签
            test_tracks: 测试数据 {name: array}

        Returns:
            处理结果
        """
        # 训练
        train_result = self.train(train_tracks, train_labels)

        # 预测和稳定性评估
        results = {}
        for name, track_data in sorted(test_tracks.items(),
                                        key=lambda x: int(x[0].split('_')[-1])):
            cleaned = self.preprocessor.clean_data(track_data)
            if len(cleaned) < 5:
                results[name] = {
                    'predictions': [],
                    'final_class': 'Unknown',
                    'stability': 0.0
                }
                continue

            frame_predictions = self.predict_realtime(track_data)
            stability = self.evaluate_stability(frame_predictions)
            results[name] = {
                'predictions': frame_predictions,
                'final_class': stability['final_class'],
                'stability': stability['stability']
            }

        return {
            'training': train_result,
            'results': results
        }
