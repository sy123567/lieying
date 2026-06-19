"""数据加载模块 - 统一管理所有数据的加载与预处理"""

import os
import numpy as np
import pandas as pd
import scipy.io as sio
import yaml


class DataLoader:
    """统一数据加载器"""

    def __init__(self, config_path: str = "config/config.yaml", base_dir: str = None):
        """
        初始化数据加载器

        Args:
            config_path: 配置文件路径
            base_dir: 数据文件基础目录
        """
        if base_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))))
        self.base_dir = base_dir

        config_full_path = os.path.join(base_dir, config_path)
        with open(config_full_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

    def load_task_a_signal(self) -> np.ndarray:
        """
        加载任务a雷达信号数据

        Returns:
            complex128 ndarray, shape=(num_pulses, num_range_bins)
        """
        mat_path = os.path.join(self.base_dir, self.config['data']['task_a_signal'])
        data = sio.loadmat(mat_path)
        return data['signal_data']

    def load_task_b_track(self, dataset: str = "A") -> pd.DataFrame:
        """
        加载任务b航迹数据

        Args:
            dataset: "A" 或 "B" 选择数据集

        Returns:
            DataFrame 原始点迹数据
        """
        key = f"task_b_track_{dataset.lower()}"
        csv_path = os.path.join(self.base_dir, self.config['data'][key])
        df = pd.read_csv(csv_path)
        return df

    def load_task_c_train(self) -> tuple:
        """
        加载任务c训练数据

        Returns:
            (features_list, labels_list): 各航迹的特征序列和对应标签
        """
        train_dir = os.path.join(self.base_dir, self.config['data']['task_c_train'])
        features_list = []
        labels_list = []

        for category in sorted(os.listdir(train_dir)):
            cat_path = os.path.join(train_dir, category)
            if not os.path.isdir(cat_path):
                continue
            for fname in sorted(os.listdir(cat_path)):
                if fname.endswith('.csv'):
                    fpath = os.path.join(cat_path, fname)
                    df = pd.read_csv(fpath)
                    features_list.append(df.values)
                    labels_list.append(category)

        return features_list, labels_list

    def load_task_c_test(self) -> dict:
        """
        加载任务c测试数据

        Returns:
            dict: {track_name: feature_array}
        """
        test_dir = os.path.join(self.base_dir, self.config['data']['task_c_test'])
        test_data = {}

        for fname in sorted(os.listdir(test_dir)):
            if fname.endswith('.csv'):
                fpath = os.path.join(test_dir, fname)
                df = pd.read_csv(fpath)
                track_name = fname.replace('.csv', '')
                test_data[track_name] = df.values

        return test_data

    def load_submission_examples(self) -> dict:
        """加载提交示例文件"""
        example_dir = os.path.join(self.base_dir, "userCommitFile_example")
        examples = {}
        for fname in os.listdir(example_dir):
            if fname.endswith('.csv'):
                fpath = os.path.join(example_dir, fname)
                examples[fname] = pd.read_csv(fpath)
        return examples
