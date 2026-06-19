"""生成初赛提交文件脚本

运行方式:
    python generate_submissions.py

输出文件:
    outputs/Target_submission.csv   - 任务a: 目标参数估计
    outputs/Track_A_submission.csv  - 任务b: 航迹A点迹序列
    outputs/Track_B_submission.csv  - 任务b: 航迹B点迹序列
    outputs/predictions.csv         - 任务c: 航迹分类标签
"""

import os
import sys
import yaml
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils.data_loader import DataLoader
from src.task_a.pipeline import TaskAPipeline
from src.task_b.pipeline import TaskBPipeline
from src.task_c.pipeline import TaskCPipeline


def main():
    """生成所有初赛提交文件"""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, 'outputs')
    os.makedirs(output_dir, exist_ok=True)

    # 加载配置
    with open(os.path.join(base_dir, 'config/config.yaml'), 'r') as f:
        config = yaml.safe_load(f)

    loader = DataLoader(base_dir=base_dir)

    # ==================== 任务a ====================
    print("=" * 60)
    print("任务a: 多目标参数估计")
    print("=" * 60)

    signal = loader.load_task_a_signal()
    print(f"信号数据: shape={signal.shape}, dtype={signal.dtype}")

    pipeline_a = TaskAPipeline(config['task_a'])
    results_a = pipeline_a.process(signal)

    print(f"检测到 {results_a['num_targets']} 个目标:")
    for i in range(results_a['num_targets']):
        print(f"  目标{i+1}: 距离={results_a['ranges'][i]:.0f}m, "
              f"速度={results_a['velocities'][i]:.0f}m/s, "
              f"加速度={results_a['accelerations'][i]:.2f}m/s²")

    submission_a = pipeline_a.generate_submission(results_a)
    submission_a.to_csv(os.path.join(output_dir, 'Target_submission.csv'),
                        index=False, encoding='utf-8')
    print(f"已保存: outputs/Target_submission.csv ({len(submission_a)} 行)")
    print()

    # ==================== 任务b ====================
    print("=" * 60)
    print("任务b: 目标跟踪与航迹生成")
    print("=" * 60)

    # Track A
    df_a = loader.load_task_b_track("A")
    print(f"数据集A: {len(df_a)} 个点迹")

    pipeline_b_a = TaskBPipeline(config['task_b'])
    results_b_a = pipeline_b_a.process(df_a)
    submission_b_a = pipeline_b_a.generate_submission("A")
    submission_b_a.to_csv(os.path.join(output_dir, 'Track_A_submission.csv'),
                          index=False, encoding='utf-8')
    print(f"  航迹数: {results_b_a['num_tracks']}, "
          f"点迹数: {len(submission_b_a)}")
    print(f"  已保存: outputs/Track_A_submission.csv")

    # Track B
    df_b = loader.load_task_b_track("B")
    print(f"数据集B: {len(df_b)} 个点迹")

    pipeline_b_b = TaskBPipeline(config['task_b'])
    results_b_b = pipeline_b_b.process(df_b)
    submission_b_b = pipeline_b_b.generate_submission("B")
    submission_b_b.to_csv(os.path.join(output_dir, 'Track_B_submission.csv'),
                          index=False, encoding='utf-8')
    print(f"  航迹数: {results_b_b['num_tracks']}, "
          f"点迹数: {len(submission_b_b)}")
    print(f"  已保存: outputs/Track_B_submission.csv")
    print()

    # ==================== 任务c ====================
    print("=" * 60)
    print("任务c: 航迹分类")
    print("=" * 60)

    train_tracks, train_labels = loader.load_task_c_train()
    test_tracks = loader.load_task_c_test()
    print(f"训练集: {len(train_tracks)} 条航迹")
    print(f"测试集: {len(test_tracks)} 条航迹")

    pipeline_c = TaskCPipeline(config['task_c'])
    results_c = pipeline_c.process(train_tracks, train_labels, test_tracks)

    cv_mean = results_c['training']['training_result']['cv_mean']
    cv_std = results_c['training']['training_result']['cv_std']
    print(f"交叉验证准确率: {cv_mean:.4f} ± {cv_std:.4f}")
    print("分类结果:")
    for name, label in results_c['predictions'].items():
        print(f"  {name}: {label}")

    results_c['submission'].to_csv(
        os.path.join(output_dir, 'predictions.csv'),
        index=False, encoding='utf-8')
    print(f"已保存: outputs/predictions.csv ({len(results_c['submission'])} 行)")
    print()

    # ==================== 汇总 ====================
    print("=" * 60)
    print("提交文件汇总")
    print("=" * 60)
    for fname in ['Target_submission.csv', 'Track_A_submission.csv',
                  'Track_B_submission.csv', 'predictions.csv']:
        fpath = os.path.join(output_dir, fname)
        size = os.path.getsize(fpath)
        print(f"  {fname}: {size} bytes")

    print("\n所有提交文件已生成完毕!")
    print("提交目录: outputs/")


if __name__ == '__main__':
    main()
