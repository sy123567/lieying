"""航迹分类器模块 - 基于机器学习的目标分类"""

import numpy as np
from typing import List, Tuple
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, confusion_matrix


class TrackClassifier:
    """航迹分类器"""

    # 六类目标
    CATEGORIES = [
        'Bird', 'Fixed-wing UAV', 'Helicopter',
        'Passenger ship', 'Rotary drone', 'Speedboat'
    ]

    def __init__(self, method: str = "random_forest", n_estimators: int = 200,
                 max_depth: int = 15, random_state: int = 42):
        """
        初始化分类器

        Args:
            method: 分类方法 (random_forest / svm / gradient_boosting)
            n_estimators: 集成学习估计器数量
            max_depth: 树最大深度
            random_state: 随机种子
        """
        self.method = method
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()

        if method == "random_forest":
            self.model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state,
                class_weight='balanced'
            )
        elif method == "gradient_boosting":
            self.model = GradientBoostingClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state
            )
        elif method == "svm":
            self.model = SVC(
                kernel='rbf', C=10.0, gamma='scale',
                random_state=random_state,
                class_weight='balanced'
            )
        else:
            self.model = RandomForestClassifier(
                n_estimators=n_estimators, random_state=random_state
            )

        self.is_trained = False

    def train(self, features: np.ndarray, labels: List[str]) -> dict:
        """
        训练分类器

        Args:
            features: 特征矩阵, shape=(num_samples, num_features)
            labels: 标签列表

        Returns:
            训练结果 (交叉验证分数等)
        """
        # 标签编码
        encoded_labels = self.label_encoder.fit_transform(labels)

        # 特征标准化
        X_scaled = self.scaler.fit_transform(features)

        # 交叉验证评估
        cv_scores = cross_val_score(self.model, X_scaled, encoded_labels, cv=5)

        # 训练最终模型
        self.model.fit(X_scaled, encoded_labels)
        self.is_trained = True

        return {
            'cv_mean': float(cv_scores.mean()),
            'cv_std': float(cv_scores.std()),
            'cv_scores': cv_scores.tolist(),
            'classes': self.label_encoder.classes_.tolist()
        }

    def predict(self, features: np.ndarray) -> List[str]:
        """
        预测分类

        Args:
            features: 特征矩阵

        Returns:
            预测标签列表
        """
        if not self.is_trained:
            raise RuntimeError("分类器未训练")

        X_scaled = self.scaler.transform(features)
        predictions = self.model.predict(X_scaled)
        return self.label_encoder.inverse_transform(predictions).tolist()

    def evaluate(self, features: np.ndarray, labels: List[str]) -> dict:
        """
        评估分类器性能

        Args:
            features: 测试特征
            labels: 真实标签

        Returns:
            评估指标
        """
        predictions = self.predict(features)
        encoded_true = self.label_encoder.transform(labels)
        encoded_pred = self.label_encoder.transform(predictions)

        # Only include labels that appear in the data
        present_labels = sorted(set(encoded_true) | set(encoded_pred))
        present_names = [self.label_encoder.classes_[i] for i in present_labels]

        report = classification_report(encoded_true, encoded_pred,
                                       labels=present_labels,
                                       target_names=present_names,
                                       output_dict=True,
                                       zero_division=0)
        cm = confusion_matrix(encoded_true, encoded_pred, labels=present_labels)

        accuracy = sum(1 for p, t in zip(predictions, labels) if p == t) / len(labels)

        return {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'predictions': predictions
        }
