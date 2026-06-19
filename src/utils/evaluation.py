"""评估模块 - 各任务评分指标实现"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple


class Evaluator:
    """统一评估器"""

    @staticmethod
    def evaluate_task_a(predicted: Dict, ground_truth: Dict) -> Dict:
        """
        任务a评分: 参数估计精度

        Args:
            predicted: 预测结果 {'num_targets': int, 'ranges': list, 'velocities': list, 'accelerations': list}
            ground_truth: 真实值 (同结构)

        Returns:
            评分结果字典
        """
        scores = {}
        params = ['ranges', 'velocities', 'accelerations']

        for param in params:
            pred = np.array(predicted[param])
            gt = np.array(ground_truth[param])

            if len(pred) != len(gt):
                scores[param] = 60
                continue

            pred_sorted = np.sort(pred)
            gt_sorted = np.sort(gt)
            errors = np.abs(pred_sorted - gt_sorted) / (np.abs(gt_sorted) + 1e-10)
            max_error = np.max(errors)

            if max_error <= 0.03:
                scores[param] = 100
            elif max_error <= 0.05:
                scores[param] = 90
            elif max_error <= 0.10:
                scores[param] = 80
            else:
                scores[param] = 60

        target_score = 100 if predicted['num_targets'] == ground_truth['num_targets'] else 60
        scores['num_targets'] = target_score
        scores['total'] = np.mean(list(scores.values()))
        return scores

    @staticmethod
    def evaluate_task_b(predicted_tracks: List[pd.DataFrame],
                        ground_truth_tracks: List[pd.DataFrame]) -> Dict:
        """
        任务b评分: 航迹关联正确率 (F1-score)

        Args:
            predicted_tracks: 预测航迹列表
            ground_truth_tracks: 真值航迹列表

        Returns:
            评分结果字典
        """
        if not predicted_tracks or not ground_truth_tracks:
            return {'f1_score': 0.0, 'precision': 0.0, 'recall': 0.0}

        total_correct_pred = 0
        total_pred_length = 0
        total_gt_length = 0

        for gt_track in ground_truth_tracks:
            total_gt_length += len(gt_track)

        for pred_track in predicted_tracks:
            total_pred_length += len(pred_track)
            for gt_track in ground_truth_tracks:
                matched = pd.merge(pred_track, gt_track, on=['fpga_time', 'range'],
                                   how='inner')
                total_correct_pred += len(matched)

        precision = total_correct_pred / max(total_pred_length, 1)
        recall = total_correct_pred / max(total_gt_length, 1)

        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0

        return {'f1_score': f1, 'precision': precision, 'recall': recall}

    @staticmethod
    def evaluate_task_c(predicted_labels: List[str],
                        ground_truth_labels: List[str]) -> Dict:
        """
        任务c评分: 分类准确率

        Args:
            predicted_labels: 预测标签列表
            ground_truth_labels: 真实标签列表

        Returns:
            评分结果字典
        """
        correct = sum(1 for p, g in zip(predicted_labels, ground_truth_labels)
                      if p == g)
        total = len(ground_truth_labels)
        accuracy = correct / max(total, 1)

        return {
            'accuracy': accuracy,
            'correct': correct,
            'total': total,
            'score': accuracy * 100
        }

    @staticmethod
    def compute_preliminary_score(task_a_score: float, task_b_score: float,
                                  task_c_score: float) -> float:
        """
        计算初赛总成绩

        初赛成绩 = a)项得分 * 30% + b)项得分 * 60% + c)项得分 * 10%
        """
        return task_a_score * 0.30 + task_b_score * 0.60 + task_c_score * 0.10
