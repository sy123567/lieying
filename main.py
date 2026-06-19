"""猎鹰雷达目标检测与分类系统 - 主入口"""

import os
import sys
import yaml
import numpy as np
import pandas as pd

from src.utils.data_loader import DataLoader
from src.task_a.pipeline import TaskAPipeline
from src.task_b.pipeline import TaskBPipeline
from src.task_c.pipeline import TaskCPipeline
from src.finals.pipeline import FinalsPipeline


def load_config(config_path: str = "config/config.yaml") -> dict:
    """加载配置文件"""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    full_path = os.path.join(base_dir, config_path)
    with open(full_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def run_task_a(config: dict, data_loader: DataLoader):
    """执行任务a: 雷达信号处理"""
    print("=" * 60)
    print("任务a: 多目标积累检测全流程信号处理")
    print("=" * 60)

    # 加载信号数据
    signal_data = data_loader.load_task_a_signal()
    print(f"信号数据维度: {signal_data.shape}")

    # 构建处理流水线
    pipeline = TaskAPipeline(config['task_a'])

    # 执行处理
    results = pipeline.process(signal_data)

    print(f"检测到 {results['num_targets']} 个目标")
    for i in range(results['num_targets']):
        print(f"  目标{i+1}: 距离={results['ranges'][i]:.0f}m, "
              f"速度={results['velocities'][i]:.0f}m/s, "
              f"加速度={results['accelerations'][i]:.1f}m/s²")

    # 生成提交文件
    submission = pipeline.generate_submission(results)
    output_path = os.path.join(config['output']['dir'], "Target_submission.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    submission.to_csv(output_path, index=False, encoding='utf-8')
    print(f"已保存: {output_path}")

    return results


def run_task_b(config: dict, data_loader: DataLoader, dataset: str = "A"):
    """执行任务b: 目标跟踪与航迹生成"""
    print("=" * 60)
    print(f"任务b: 目标跟踪与航迹生成 (数据集{dataset})")
    print("=" * 60)

    # 加载点迹数据
    df = data_loader.load_task_b_track(dataset)
    print(f"点迹数据维度: {df.shape}")

    # 构建处理流水线
    pipeline = TaskBPipeline(config['task_b'])

    # 执行处理
    results = pipeline.process(df)

    print(f"生成 {results['num_tracks']} 条航迹")

    # 生成提交文件
    submission = pipeline.generate_submission(dataset)
    output_path = os.path.join(config['output']['dir'],
                               f"Track_{dataset}_submission.csv")
    submission.to_csv(output_path, index=False, encoding='utf-8')
    print(f"已保存: {output_path}")

    return results


def run_task_c(config: dict, data_loader: DataLoader):
    """执行任务c: 航迹分类"""
    print("=" * 60)
    print("任务c: 基于航迹特征的目标分类识别")
    print("=" * 60)

    # 加载数据
    train_tracks, train_labels = data_loader.load_task_c_train()
    test_tracks = data_loader.load_task_c_test()
    print(f"训练样本: {len(train_tracks)}, 测试样本: {len(test_tracks)}")

    # 构建处理流水线
    pipeline = TaskCPipeline(config['task_c'])

    # 执行处理
    results = pipeline.process(train_tracks, train_labels, test_tracks)

    print(f"训练交叉验证准确率: {results['training']['training_result']['cv_mean']:.4f}")
    print("预测结果:")
    for name, label in results['predictions'].items():
        print(f"  {name}: {label}")

    # 保存提交文件
    output_path = os.path.join(config['output']['dir'], "predictions.csv")
    results['submission'].to_csv(output_path, index=False)
    print(f"已保存: {output_path}")

    return results


def run_finals(config: dict, data_loader: DataLoader):
    """执行决赛: AI实时分类"""
    print("=" * 60)
    print("决赛: AI目标识别分类 (无人机/民航/鸟)")
    print("=" * 60)

    # 加载数据
    train_tracks, train_labels = data_loader.load_task_c_train()
    test_tracks = data_loader.load_task_c_test()
    print(f"训练样本: {len(train_tracks)}, 测试样本: {len(test_tracks)}")

    # 构建处理流水线
    pipeline = FinalsPipeline(config['finals'])

    # 执行处理
    results = pipeline.process(train_tracks, train_labels, test_tracks)

    print(f"训练准确率: {results['training'].get('test_accuracy', 'N/A')}")
    print("实时分类结果:")
    for name, result in results['results'].items():
        print(f"  {name}: {result['final_class']} "
              f"(稳定性: {result['stability']:.2f})")

    return results


def main():
    """主函数"""
    config = load_config()
    data_loader = DataLoader(base_dir=os.path.dirname(os.path.abspath(__file__)))

    print("猎鹰雷达目标检测与分类系统 v1.0")
    print("=" * 60)

    # 运行所有任务
    results = {}

    # 任务a
    results['task_a'] = run_task_a(config, data_loader)
    print()

    # 任务b
    results['task_b_A'] = run_task_b(config, data_loader, "A")
    print()
    results['task_b_B'] = run_task_b(config, data_loader, "B")
    print()

    # 任务c
    results['task_c'] = run_task_c(config, data_loader)
    print()

    # 决赛
    results['finals'] = run_finals(config, data_loader)

    print("\n" + "=" * 60)
    print("所有任务处理完成!")
    return results


if __name__ == "__main__":
    main()
