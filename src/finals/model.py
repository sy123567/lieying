"""决赛AI分类模型 - 基于sklearn的集成学习模型"""

import numpy as np
from typing import List, Dict
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    VotingClassifier
)
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report


class ClassificationModel:
    """AI目标分类模型 (无人机/民航/鸟 三分类)"""

    # 决赛三分类目标
    TARGET_CLASSES = ['UAV', 'Civil Aviation', 'Bird']

    # 初赛六类到决赛三类映射
    CLASS_MAPPING = {
        'Fixed-wing UAV': 'UAV',
        'Rotary drone': 'UAV',
        'Helicopter': 'Civil Aviation',
        'Passenger ship': 'Civil Aviation',
        'Bird': 'Bird',
        'Speedboat': 'Civil Aviation'
    }

    def __init__(self, hidden_layers: List[int] = None,
                 random_state: int = 42):
        """
        初始化分类模型 (集成学习)

        Args:
            hidden_layers: 不使用(保留接口)
            random_state: 随机种子
        """
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()

        # 使用投票集成
        rf = RandomForestClassifier(
            n_estimators=300, max_depth=20,
            random_state=random_state, class_weight='balanced'
        )
        gb = GradientBoostingClassifier(
            n_estimators=200, max_depth=8,
            random_state=random_state
        )
        svm = SVC(
            kernel='rbf', C=10.0, gamma='scale',
            probability=True, random_state=random_state
        )

        self.model = VotingClassifier(
            estimators=[('rf', rf), ('gb', gb), ('svm', svm)],
            voting='soft'
        )

        self.is_trained = False

    def map_labels(self, labels: List[str]) -> List[str]:
        """将6分类标签映射为3分类"""
        return [self.CLASS_MAPPING.get(label, label) for label in labels]

    def train(self, features: np.ndarray, labels: List[str]) -> Dict:
        """
        训练模型

        Args:
            features: 特征矩阵
            labels: 标签 (6分类或3分类)

        Returns:
            训练指标
        """
        # 映射到3分类
        mapped_labels = self.map_labels(labels)
        encoded = self.label_encoder.fit_transform(mapped_labels)

        # 标准化
        X_scaled = self.scaler.fit_transform(features)

        # 训练
        self.model.fit(X_scaled, encoded)
        self.is_trained = True

        # 训练集评估
        train_pred = self.model.predict(X_scaled)
        accuracy = np.mean(train_pred == encoded)

        return {
            'train_accuracy': float(accuracy),
            'num_classes': len(self.label_encoder.classes_),
            'classes': self.label_encoder.classes_.tolist()
        }

    def predict(self, features: np.ndarray) -> List[str]:
        """预测分类"""
        if not self.is_trained:
            raise RuntimeError("模型未训练")
        X_scaled = self.scaler.transform(features)
        pred = self.model.predict(X_scaled)
        return self.label_encoder.inverse_transform(pred).tolist()

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """预测概率"""
        if not self.is_trained:
            raise RuntimeError("模型未训练")
        X_scaled = self.scaler.transform(features)
        return self.model.predict_proba(X_scaled)

    def predict_realtime(self, features_sequence: List[np.ndarray]) -> List[str]:
        """
        实时逐帧分类 (从第5帧开始输出)

        Args:
            features_sequence: 逐帧特征列表

        Returns:
            逐帧预测结果
        """
        predictions = []
        for feat in features_sequence:
            feat_2d = feat.reshape(1, -1)
            pred = self.predict(feat_2d)
            predictions.append(pred[0])
        return predictions
