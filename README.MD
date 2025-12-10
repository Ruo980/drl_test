# 深度强化学习测试框架

本项目是一个用于测试和比较深度强化学习算法的框架，目前支持 DQN、DDQN 和 A2C 算法，主要针对 CartPole-v1 环境进行测试。

## 项目结构

```
drl-test/
├── drl_test/             # 核心代码目录
│   ├── algorithms/       # 算法实现
│   │   ├── __init__.py
│   │   ├── a2c.py        # A2C算法
│   │   ├── ddqn.py       # DDQN算法
│   │   └── dqn.py        # DQN算法
│   ├── config.py         # 配置文件
│   ├── environments/     # 环境相关代码
│   └── utils/            # 工具函数
│       ├── __init__.py
│       ├── replay_buffer.py  # 经验回放缓冲区
│       └── visualization.py  # 可视化工具
├── train.py              # DQN和DDQN训练脚本
├── train_a2c.py          # A2C训练脚本
├── visualize_results.py  # 结果可视化脚本
├── interpolate_data.py   # 数据插值处理脚本
├── requirements.txt      # 依赖库
└── results/              # 结果保存目录
```

## train.py

### 功能

训练 DQN 和 DDQN 算法，并比较它们在 CartPole-v1 环境上的性能。

### 输入

- 配置参数：从`drl_test/config.py`中读取以下配置
  - `ENV_CONFIG`: 环境配置
  - `DQN_CONFIG`: DQN 算法配置（学习率、经验回放缓冲区大小等）
  - `TRAIN_CONFIG`: 训练配置（训练回合数、每回合最大步数、评估间隔等）
- 命令行：无直接参数输入

### 输出

- **控制台输出**：

  - 训练过程日志（回合数、奖励、平均奖励、探索率、步数等）
  - 定期评估结果
  - 训练完成后的总时间
  - 算法性能比较结果

- **生成文件**（保存到`results/`目录）：
  - `dqn_model.pth`: DQN 模型文件
  - `ddqn_model.pth`: DDQN 模型文件
  - `dqn_rewards.txt`: DQN 训练奖励数据（单列 TXT 文件）
  - `ddqn_rewards.txt`: DDQN 训练奖励数据（单列 TXT 文件）
  - `dqn_convergence.png`: DQN 收敛图
  - `ddqn_convergence.png`: DDQN 收敛图

## visualize_results.py

### 功能

可视化强化学习训练结果，绘制训练奖励曲线和滑动平均曲线。

### 输入

- **命令行参数**：
  - `--dataset`: 指定要可视化的数据集（dqn、ddqn 或 a2c），默认是 ddqn
  - `--file_path`: 指定数据文件的路径，默认是 results 目录下对应算法的 rewards.txt
  - `--save_dir`: 指定图表保存目录，默认是 config 中配置的保存路径

### 输出

- **显示内容**：

  - 原始奖励曲线
  - 滑动平均奖励曲线
  - 最大奖励参考线
  - 平均奖励参考线

- **生成文件**（保存到指定目录）：
  - `{algorithm}_visualization.png`: 可视化图表（如 dqn_visualization.png）

## interpolate_data.py

### 功能

对数据进行插值处理，将数据扩展到指定的目标长度（默认 10000 行）。

### 输入

- **命令行参数**：
  - `--input`: 输入数据文件路径，默认是 results/dqn_rewards.txt
  - `--output_dir`: 输出目录路径，默认是"插值数据"
  - `--target_length`: 目标数据行数，默认是 10000

### 输出

- **控制台输出**：

  - 数据读取信息
  - 插值过程信息
  - 目录创建信息
  - 文件保存信息

- **生成文件**（保存到指定的输出目录）：
  - `{original_filename}_interpolated.txt`: 插值后的数据文件
  - `{original_filename}_comparison.png`: 原始数据和插值数据的对比图

## 使用方法

### 训练 DQN 和 DDQN

```bash
python train.py
```

### 训练 A2C

```bash
python train_a2c.py
```

### 可视化训练结果

```bash
# 可视化DDQN结果（默认）
python visualize_results.py

# 可视化DQN结果
python visualize_results.py --dataset dqn

# 可视化A2C结果
python visualize_results.py --dataset a2c
```

### 数据插值处理

```bash
# 使用默认参数处理DQN数据
python interpolate_data.py

# 处理指定文件
python interpolate_data.py --input results/ddqn_rewards.txt --output_dir 插值结果
```

## 依赖库

项目依赖的主要库包括：

- gymnasium: 强化学习环境
- numpy: 数值计算
- torch: 深度学习框架
- matplotlib: 数据可视化
- seaborn: 统计数据可视化
- pandas: 数据处理
- scipy: 科学计算

可以通过以下命令安装所有依赖：

```bash
pip install -r requirements.txt
```
