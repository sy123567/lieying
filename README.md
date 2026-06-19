# 猎鹰 - 雷达目标检测与分类系统

## 项目简介

本项目为雷达目标检测与分类竞赛的完整工程实现，覆盖初赛三个任务和决赛AI分类任务。

**初赛任务:**
- **任务a (30%):** 多目标积累检测信号处理（脉冲压缩 → 相参积累 → CFAR检测 → 参数估计）
- **任务b (60%):** 目标跟踪与航迹生成（卡尔曼滤波 + 数据关联 + 航迹管理）
- **任务c (10%):** 航迹分类识别（特征提取 + 随机森林分类）

**决赛任务:**
- AI实时目标分类（无人机/民航/鸟 三分类）

## 环境要求

- Python >= 3.10
- 操作系统: Windows / Linux / macOS

## 安装步骤

```bash
# 1. 克隆仓库
git clone https://github.com/sy123567/lieying.git
cd lieying

# 2. 安装依赖
pip install -r requirements.txt
```

### 依赖包清单

| 包名 | 版本 | 用途 |
|------|------|------|
| numpy | >= 1.24.0 | 数值计算 |
| scipy | >= 1.10.0 | 信号处理 |
| pandas | >= 2.0.0 | 数据处理 |
| scikit-learn | >= 1.3.0 | 机器学习 |
| matplotlib | >= 3.7.0 | 可视化 |
| h5py | >= 3.8.0 | MAT文件读取 |
| PyYAML | >= 6.0 | 配置文件 |
| pytest | >= 7.0.0 | 测试框架 |

## 运行方式

### 一键生成全部提交文件

```bash
python generate_submissions.py
```

输出文件保存在 `outputs/` 目录：
- `Target_submission.csv` — 任务a结果
- `Track_A_submission.csv` — 任务b航迹A结果
- `Track_B_submission.csv` — 任务b航迹B结果
- `predictions.csv` — 任务c分类结果

### 分模块运行

```bash
# 运行完整流程 (所有任务)
python main.py
```

### 运行测试

```bash
# 运行全部测试
python -m pytest tests/ -v

# 运行单个模块测试
python -m pytest tests/test_task_a.py -v
python -m pytest tests/test_task_b.py -v
python -m pytest tests/test_task_c.py -v
python -m pytest tests/test_finals.py -v

# 运行集成测试 (需要数据文件)
python -m pytest tests/test_integration.py -v
```

## 项目结构

```
lieying/
├── main.py                     # 系统主入口
├── generate_submissions.py     # 提交文件生成脚本
├── requirements.txt            # Python依赖
├── config/
│   └── config.yaml            # 全局参数配置
├── src/
│   ├── task_a/                # 任务a: 雷达信号处理
│   │   ├── pulse_compression.py    # LFM脉冲压缩 (匹配滤波)
│   │   ├── coherent_integration.py # 相参积累 (MTD/FFT)
│   │   ├── cfar_detection.py       # CFAR恒虚警检测
│   │   ├── parameter_estimation.py # 多目标参数估计
│   │   └── pipeline.py            # 处理流水线
│   ├── task_b/                # 任务b: 目标跟踪
│   │   ├── kalman_filter.py        # 卡尔曼滤波器
│   │   ├── data_association.py     # 数据关联 (最近邻/GNN)
│   │   ├── track_management.py     # 航迹管理
│   │   └── pipeline.py            # 处理流水线
│   ├── task_c/                # 任务c: 航迹分类
│   │   ├── feature_extraction.py   # 20维统计特征提取
│   │   ├── classifier.py          # 分类器 (RF/SVM/GBDT)
│   │   └── pipeline.py            # 处理流水线
│   ├── finals/                # 决赛: AI分类
│   │   ├── data_preprocessing.py   # 数据清洗与预处理
│   │   ├── feature_engineering.py  # 50维特征融合
│   │   ├── model.py               # 集成学习模型
│   │   ├── train.py               # 训练模块
│   │   └── pipeline.py            # 实时分类流水线
│   └── utils/                 # 公共工具
│       ├── data_loader.py         # 数据加载器
│       └── evaluation.py          # 评估器
├── tests/                     # 测试
├── outputs/                   # 输出文件目录
├── docs/                      # 文档
│   ├── architecture.md        # 架构设计文档
│   └── test_report.md         # 测试报告
└── 数据文件                    # 竞赛数据
    ├── a)_Target_dataset.mat
    ├── b)_Track_A_dataset.csv
    ├── b)_Track_B_dataset.csv
    ├── c)_classification_dataset_split/
    └── c)_classification_test_data/
```

## 核心算法说明

### 任务a: 雷达信号处理

1. **脉冲压缩** (`pulse_compression.py`)
   - 算法: 频域匹配滤波 (FFT → 共轭相乘 → IFFT)
   - 原理: H_matched(f) = conj(S_ref(f))
   - 增益: 脉冲压缩比 = B × T (时宽带宽积)

2. **相参积累** (`coherent_integration.py`)
   - 算法: 慢时间维加窗FFT (MTD)
   - 原理: 目标回波相位变化转换为多普勒峰值
   - 增益: 10*log10(N) dB, N为CPI脉冲数

3. **CFAR检测** (`cfar_detection.py`)
   - 支持方法: CA-CFAR / OS-CFAR / GO-CFAR
   - 门限: alpha = N * (Pfa^(-1/N) - 1)
   - 二维联合检测 + 局部峰值验证

4. **参数估计** (`parameter_estimation.py`)
   - 距离: range = index × 距离分辨率
   - 速度: 多普勒频移转换
   - 加速度: 相位差分法

### 任务b: 目标跟踪

1. **卡尔曼滤波** (`kalman_filter.py`)
   - 模型: 6维匀速运动模型 [r, az, el, vr, vaz, vel]
   - 递推: 预测 → 新息计算 → 卡尔曼增益 → 状态更新

2. **数据关联** (`data_association.py`)
   - 门限: 马氏距离 d_M < gate_threshold
   - 分配: 最近邻贪心算法 / 全局最近邻

3. **航迹管理** (`track_management.py`)
   - 起始: M/N逻辑 (3连续命中确认)
   - 维持: 卡尔曼滤波更新
   - 终止: 连续5帧丢失删除

### 任务c: 航迹分类

- 特征: 20维统计特征 (速度/距离/SNR/方位/俯仰 的 mean/std/max/min/rate)
- 分类器: 随机森林 (200棵树, max_depth=15)
- 六类目标: Bird / Fixed-wing UAV / Helicopter / Passenger ship / Rotary drone / Speedboat

### 决赛: AI实时分类

- 特征: 50维融合特征 (统计25维 + 时序20维 + 运动模式5维)
- 模型: RF + GBDT + SVM 投票集成
- 约束: 从第5帧开始逐帧输出，禁止使用后续帧数据
- 评价: 准确率(30%) + 召回率(30%) + 处理时间(20%) + 稳定性(20%)

## 配置说明

所有算法参数在 `config/config.yaml` 中配置，无需修改代码即可调参：

```yaml
task_a:
  pulse_compression:
    bandwidth: 10.0e6       # 带宽 Hz
    pulse_width: 10.0e-6    # 脉宽 s
  cfar:
    pfa: 1.0e-6             # 虚警概率
    method: "CA-CFAR"       # 检测方法

task_b:
  association:
    gate_threshold: 50.0    # 关联门限
  track_management:
    init_threshold: 3       # 确认帧数
    delete_threshold: 5     # 删除帧数

task_c:
  classifier:
    method: "random_forest"
    n_estimators: 200
```

## 测试结果

| 测试类型 | 数量 | 通过率 |
|----------|------|--------|
| 单元测试 | 59 | 100% |
| 集成测试 | 10 | 100% |
| **总计** | **69** | **100%** |

任务c分类准确率: 74.24% (5-fold CV)
决赛模型准确率: 91.67%

## 提交文件格式

| 文件 | 列名 | 说明 |
|------|------|------|
| Target_submission.csv | 目序,距,速,加度 | 各目标的参数估计 |
| Track_A_submission.csv | 航批,fpga时,距,方,俯 | 航迹A的点迹序列 |
| Track_B_submission.csv | 航批,fpga时,距,方,俯 | 航迹B的点迹序列 |
| predictions.csv | name,label | 18条航迹分类标签 |

## 作者

猎鹰团队
