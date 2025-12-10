# 环境配置 - 推荐使用适合A2C的连续动作空间环境
ENV_CONFIG = {
    "id": "MountainCarContinuous-v0",  # 连续动作空间环境，更适合A2C算法
    "render_mode": None,  # 不渲染图形界面以加速训练
}

# DQN 算法配置
DQN_CONFIG = {
    "gamma": 0.99,  # 折扣因子
    "epsilon_start": 1.0,  # 探索率起始值
    "epsilon_end": 0.01,  # 探索率最小值
    "epsilon_decay": 0.995,  # 探索率衰减率
    "tau": 0.005,  # 目标网络软更新参数
    "batch_size": 64,  # 批处理大小
    "learning_rate": 1e-4,  # 学习率
    "memory_capacity": 10000,  # 经验回放缓冲区容量
    "target_update_interval": 1,  # 目标网络更新间隔
}

# A2C 算法配置
A2C_CONFIG = {
    "gamma": 0.99,  # 折扣因子
    "actor_learning_rate": 5e-4,  # Actor网络学习率，增加以提高学习速度
    "critic_learning_rate": 1e-3,  # Critic网络学习率
    "n_step": 10,  # 增加多步回报长度以提高稳定性
}

# 训练配置
TRAIN_CONFIG = {
    "num_episodes": 3000,  # 训练回合数
    "max_steps_per_episode": 1000,  # 每回合最大步数
    "eval_interval": 50,  # 评估间隔
    "save_path": "results",  # 结果保存路径
}
