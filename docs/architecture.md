# 猎鹰雷达目标检测与分类系统 - 架构设计文档

## 1. 系统概述

本系统面向雷达目标检测与分类竞赛，实现从原始雷达回波信号到目标分类的全链路处理。系统覆盖初赛三个任务和决赛AI分类任务。

### 1.1 竞赛任务

| 阶段 | 任务 | 内容 | 权重 |
|------|------|------|------|
| 初赛 | 任务a | 多目标积累检测信号处理 | 30% |
| 初赛 | 任务b | 目标跟踪与航迹生成 | 60% |
| 初赛 | 任务c | 航迹分类识别 | 10% |
| 决赛 | AI分类 | 无人机/民航/鸟 实时分类 | 100% |

### 1.2 技术栈

- **语言**: Python 3.12
- **信号处理**: NumPy, SciPy
- **数据处理**: Pandas
- **机器学习**: Scikit-learn
- **可视化**: Matplotlib
- **配置管理**: PyYAML
- **测试框架**: Pytest

## 2. 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        猎鹰系统主入口 (main.py)                    │
├────────────┬────────────┬────────────┬──────────────────────────┤
│  任务a模块  │  任务b模块  │  任务c模块  │      决赛AI模块           │
│ (task_a/)  │ (task_b/)  │ (task_c/)  │     (finals/)            │
├────────────┴────────────┴────────────┴──────────────────────────┤
│                      工具模块 (utils/)                            │
│              DataLoader | Evaluator | Config                      │
├─────────────────────────────────────────────────────────────────┤
│                      数据层 (data files)                          │
│   .mat信号 | .csv点迹 | .csv航迹分类训练/测试数据                    │
└─────────────────────────────────────────────────────────────────┘
```

## 3. 模块设计

### 3.1 任务a: 雷达信号处理 (`src/task_a/`)

#### 处理流程
```
原始回波信号 → 脉冲压缩 → 相参积累(MTD) → CFAR检测 → 参数估计 → 输出
(300×8000)    匹配滤波    慢时间FFT    恒虚警检测   距离/速度/加速度
```

#### 核心组件

| 组件 | 文件 | 功能 |
|------|------|------|
| PulseCompressor | pulse_compression.py | LFM匹配滤波距离压缩 |
| CoherentIntegrator | coherent_integration.py | FFT多普勒处理/MTD |
| CFARDetector | cfar_detection.py | CA/OS/GO-CFAR恒虚警检测 |
| ParameterEstimator | parameter_estimation.py | 多目标参数估计 |
| TaskAPipeline | pipeline.py | 完整处理链编排 |

#### 关键算法

1. **脉冲压缩**: 频域匹配滤波 `H_matched = conj(FFT(ref))`, 距离分辨率 = c/(2B) = 15m
2. **相参积累**: 加窗FFT实现MTD, Hamming窗抑制旁瓣, 积累增益 ~10*log10(N)
3. **CFAR检测**: 2D联合检测 + 局部峰值验证, 可配置虚警概率
4. **参数估计**: 二次插值精确估频 + 相位差法估加速度

### 3.2 任务b: 目标跟踪 (`src/task_b/`)

#### 处理流程
```
原始点迹数据 → 预处理 → 帧分组 → 数据关联 → 滤波更新 → 航迹管理 → 输出
              异常剔除   时间分帧  最近邻/GNN  卡尔曼滤波  起始/维持/终止
```

#### 核心组件

| 组件 | 文件 | 功能 |
|------|------|------|
| KalmanTracker | kalman_filter.py | 扩展卡尔曼滤波状态估计 |
| DataAssociator | data_association.py | 最近邻/GNN数据关联 |
| TrackManager | track_management.py | 航迹生命周期管理 |
| TaskBPipeline | pipeline.py | 完整处理链编排 |

#### 关键算法

1. **状态模型**: 6维状态 [r, az, el, vr, vaz, vel], 匀速运动模型
2. **数据关联**: 马氏距离门限 + 最近邻贪心分配
3. **航迹管理**: M/N逻辑起始 (3/5), 连续丢失终止 (5帧), 最短航迹约束 (15点)

### 3.3 任务c: 航迹分类 (`src/task_c/`)

#### 处理流程
```
航迹时序数据 → 特征提取 → 特征标准化 → 分类器训练/预测 → 输出
(A_m,E_m,R_m,  20维统计特征  StandardScaler  RandomForest    6类标签
 SNR,V_m)
```

#### 核心组件

| 组件 | 文件 | 功能 |
|------|------|------|
| FeatureExtractor | feature_extraction.py | 20维统计特征提取 |
| TrackClassifier | classifier.py | RF/SVM/GBDT分类器 |
| TaskCPipeline | pipeline.py | 训练+预测流水线 |

#### 特征设计 (20维)

- 速度统计: mean, std, max, min, range
- 距离统计: mean, std, rate
- SNR统计: mean, std, range
- 方位统计: mean, std, rate
- 俯仰统计: mean, std, abs_mean
- 全局: track_length, velocity_change_rate, range_std_ratio

#### 六类目标

| 类别 | 英文 | 运动特征 |
|------|------|----------|
| 固定翼无人机 | Fixed-wing UAV | 中速、规律航线 |
| 旋翼无人机 | Rotary drone | 悬停、机动性强 |
| 直升机 | Helicopter | 中速、较稳定 |
| 鸟 | Bird | 低速、俯仰变化大 |
| 客轮 | Passenger ship | 低速、大目标 |
| 快艇 | Speedboat | 中高速、海面 |

### 3.4 决赛: AI分类 (`src/finals/`)

#### 处理流程
```
航迹数据 → 数据清洗 → 特征工程 → 模型训练 → 实时逐帧分类 → 稳定性评估
            IQR异常剔除  50维融合特征  集成学习    从第5帧输出    类别稳定性
```

#### 核心组件

| 组件 | 文件 | 功能 |
|------|------|------|
| DataPreprocessor | data_preprocessing.py | 数据清洗/归一化/序列化 |
| FeatureEngineer | feature_engineering.py | 50维融合特征 |
| ClassificationModel | model.py | RF+GBDT+SVM投票集成 |
| Trainer | train.py | 训练与评估流程 |
| FinalsPipeline | pipeline.py | 完整实时分类流水线 |

#### 三分类映射

| 初赛六类 | 决赛三类 |
|----------|----------|
| Fixed-wing UAV, Rotary drone | 无人机 (UAV) |
| Helicopter, Passenger ship, Speedboat | 民航 (Civil Aviation) |
| Bird | 鸟 (Bird) |

#### 实时约束
- 从第5帧开始逐帧输出分类结果
- 禁止使用当前帧之后的数据
- 评价稳定性: 分类结果不能在多类间摇摆

#### 特征融合 (50维)
- 统计特征 (25维): 5列 × 5统计量(mean/std/median/range/IQR)
- 时序特征 (20维): 5列 × 4时序量(diff_mean/diff_std/diff2_mean/diff2_std)
- 运动模式 (5维): 速度稳定性/方位规律性/俯仰活动度/距离线性度/加减速频率

## 4. 数据流设计

### 4.1 输入数据格式

| 数据 | 格式 | 维度 | 说明 |
|------|------|------|------|
| 任务a信号 | .mat (complex128) | 300×8000 | 300脉冲×8000距离单元 |
| 任务b点迹A | .csv (24列) | 7387×24 | 含FPGA时间/距离/方位/俯仰/速度等 |
| 任务b点迹B | .csv (24列) | 2061×24 | 同上 |
| 任务c训练 | .csv (5列) | 变长×5 | A_m/E_m/R_m/SNR/V_m, 6类61条 |
| 任务c测试 | .csv (5列) | 变长×5 | 同上, 18条待分类 |

### 4.2 输出数据格式

| 文件 | 格式 | 列 |
|------|------|------|
| Target_submission.csv | 目序,距,速,加度 | 各目标参数估计 |
| Track_A_submission.csv | 航批,fpga时,距,方,俯 | 航迹A点迹序列 |
| Track_B_submission.csv | 航批,fpga时,距,方,俯 | 航迹B点迹序列 |
| predictions.csv | name,label | 分类标签 |

## 5. 目录结构

```
lieying/
├── main.py                    # 系统主入口
├── requirements.txt           # Python依赖
├── config/
│   └── config.yaml           # 全局参数配置
├── src/
│   ├── __init__.py
│   ├── task_a/               # 任务a: 雷达信号处理
│   │   ├── pulse_compression.py
│   │   ├── coherent_integration.py
│   │   ├── cfar_detection.py
│   │   ├── parameter_estimation.py
│   │   └── pipeline.py
│   ├── task_b/               # 任务b: 目标跟踪
│   │   ├── kalman_filter.py
│   │   ├── data_association.py
│   │   ├── track_management.py
│   │   └── pipeline.py
│   ├── task_c/               # 任务c: 航迹分类
│   │   ├── feature_extraction.py
│   │   ├── classifier.py
│   │   └── pipeline.py
│   ├── finals/               # 决赛: AI分类
│   │   ├── data_preprocessing.py
│   │   ├── feature_engineering.py
│   │   ├── model.py
│   │   ├── train.py
│   │   └── pipeline.py
│   └── utils/                # 公共工具
│       ├── data_loader.py
│       └── evaluation.py
├── tests/                    # 测试
│   ├── test_task_a.py
│   ├── test_task_b.py
│   ├── test_task_c.py
│   ├── test_finals.py
│   └── test_integration.py
├── outputs/                  # 输出目录
├── docs/                     # 文档
│   ├── architecture.md
│   └── test_report.md
└── data files                # 竞赛数据
    ├── a)_Target_dataset.mat
    ├── b)_Track_A_dataset.csv
    ├── b)_Track_B_dataset.csv
    ├── c)_classification_dataset_split/
    └── c)_classification_test_data/
```

## 6. 接口规范

### 6.1 Pipeline统一接口

所有Pipeline模块遵循统一的接口模式:

```python
class TaskXPipeline:
    def __init__(self, config: dict)          # 配置初始化
    def process(self, data, ...) -> dict      # 执行处理
    def generate_submission(self, ...) -> pd.DataFrame  # 生成提交格式
```

### 6.2 配置驱动

所有算法参数通过 `config/config.yaml` 统一管理，支持:
- 算法选择 (CFAR方法、关联方法、分类器类型)
- 参数调优 (门限、窗口、阈值)
- 路径配置 (输入输出路径)

## 7. 扩展性设计

1. **算法可替换**: 各核心算法通过策略模式(method参数)支持替换
2. **参数可配置**: YAML配置文件驱动，无需修改代码
3. **模块独立**: 各任务模块可独立运行和测试
4. **集成简便**: 统一Pipeline接口，方便组合和扩展
5. **评估标准化**: Evaluator模块实现竞赛评分逻辑

## 8. 后续优化方向

1. **任务a**: 引入Keystone变换处理加速目标、CLEAN算法改善多目标分辨
2. **任务b**: 实现JPDA多目标关联、引入IMM交互多模型
3. **任务c**: 增加深度学习特征(1D-CNN/LSTM)
4. **决赛**: 引入PyTorch实现Transformer时序模型、增加数据增强
