import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ActorNetwork(nn.Module):
    """Actor网络，支持离散和连续动作空间"""

    def __init__(self, state_size, action_size, hidden_size=128):
        super(ActorNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

        # 连续动作空间需要输出均值和标准差
        self.mu_head = nn.Linear(hidden_size, action_size)
        self.sigma_head = nn.Linear(hidden_size, action_size)

    def forward(self, state):
        """前向传播，返回动作分布参数"""
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))

        # 输出均值和标准差
        mu = torch.tanh(self.mu_head(x))  # 使用tanh限制均值在[-1,1]范围
        sigma = F.softplus(self.sigma_head(x)) + 1e-5  # 确保标准差为正

        return mu, sigma


class CriticNetwork(nn.Module):
    """Critic网络，用于估计状态价值"""

    def __init__(self, state_size, hidden_size=128):
        super(CriticNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)

    def forward(self, state):
        """前向传播，返回状态价值"""
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class A2CAgent:
    """A2C智能体，实现Advantage Actor-Critic算法"""

    def __init__(self, state_size, action_size, config):
        """初始化A2C智能体

        Args:
            state_size: 状态空间大小
            action_size: 动作空间大小
            config: 配置参数字典
        """
        self.state_size = state_size
        self.action_size = action_size
        self.config = config

        # 创建Actor和Critic网络
        self.actor = ActorNetwork(state_size, action_size)
        self.critic = CriticNetwork(state_size)

        # 定义优化器
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=config["actor_learning_rate"]
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=config["critic_learning_rate"]
        )

        # 其他配置参数
        self.gamma = config["gamma"]
        self.n_step = config.get("n_step", 5)  # 多步回报长度

        # 经验缓存
        self.states = []
        self.actions = []
        self.rewards = []
        self.next_states = []
        self.dones = []

    def select_action(self, state, evaluation=False):
        """根据当前策略选择动作

        Args:
            state: 当前状态
            evaluation: 是否为评估模式（选择概率最大的动作）

        Returns:
            选择的动作（数组形式）
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0)

        with torch.no_grad():
            mu, sigma = self.actor(state_tensor)

            if evaluation:
                # 评估模式下使用均值，确保返回数组
                return mu.numpy().flatten()
            else:
                # 连续动作空间使用正态分布采样，确保返回数组
                action_dist = torch.distributions.Normal(mu, sigma)
                action = action_dist.sample()
                return action.numpy().flatten()

    def step(self, state, action, reward, next_state, done):
        """记录一步经验并学习

        Args:
            state: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            next_state: 下一个状态
            done: 是否结束
        """
        # 将经验添加到缓存列表
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.next_states.append(next_state)
        self.dones.append(done)

        # 当缓存长度达到n_step或回合结束时，进行学习
        if len(self.states) >= self.n_step or done:
            self.learn()

    def learn(self):
        """从经验缓存中学习并更新网络参数"""
        if not self.states:
            return

        # 获取当前批次的经验数量
        batch_size = len(self.states)
        n_step = min(self.n_step, batch_size)

        # 转换为numpy数组再转为张量（提高性能）
        states = np.array(self.states[:n_step])
        actions = np.array(self.actions[:n_step])
        rewards = np.array(self.rewards[:n_step])
        next_states = np.array(self.next_states[:n_step])
        dones = np.array(self.dones[:n_step])

        # 转换为PyTorch张量
        states_tensor = torch.FloatTensor(states)
        actions_tensor = torch.FloatTensor(actions).unsqueeze(
            1
        )  # 连续动作使用FloatTensor
        rewards_tensor = torch.FloatTensor(rewards)
        next_states_tensor = torch.FloatTensor(next_states)
        dones_tensor = torch.FloatTensor(dones).unsqueeze(1)

        # 计算当前状态值
        current_values = self.critic(states_tensor)

        # 计算多步回报目标
        td_targets = torch.zeros_like(rewards_tensor)

        # 最后一步的状态价值
        with torch.no_grad():
            if n_step == batch_size and not dones[-1]:
                # 如果不是回合结束，使用bootstrapped价值估计
                next_value = self.critic(
                    torch.FloatTensor(self.next_states[-1]).unsqueeze(0)
                )
                td_targets[-1] = next_value.item()
            else:
                # 如果是回合结束，最后一步的价值为0
                td_targets[-1] = 0.0

        # 从最后一步向前计算多步回报
        for t in reversed(range(n_step)):
            if t == n_step - 1:
                # 最后一步的回报
                td_targets[t] = rewards_tensor[t] + self.gamma * td_targets[t] * (
                    1 - dones_tensor[t]
                )
            else:
                # 前面步骤的回报
                td_targets[t] = rewards_tensor[t] + self.gamma * td_targets[t + 1] * (
                    1 - dones_tensor[t]
                )

        # 转换为合适的形状
        td_targets = td_targets.unsqueeze(1)

        # 计算优势函数
        advantages = td_targets - current_values.detach()

        # Actor损失（策略梯度）
        mu, sigma = self.actor(states_tensor)

        # 计算动作的对数概率
        action_dist = torch.distributions.Normal(mu, sigma)
        log_probs = action_dist.log_prob(actions_tensor).sum(dim=1, keepdim=True)

        actor_loss = -torch.mean(log_probs * advantages)

        # Critic损失（值函数估计）
        critic_loss = F.mse_loss(current_values, td_targets)

        # 反向传播和优化
        self.actor_optimizer.zero_grad()
        self.critic_optimizer.zero_grad()

        # 先计算actor_loss和critic_loss的总和
        total_loss = actor_loss + critic_loss

        # 只进行一次反向传播
        total_loss.backward()

        # 添加梯度裁剪以提高稳定性
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=0.5)
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=0.5)

        # 更新网络参数
        self.actor_optimizer.step()
        self.critic_optimizer.step()

        # 更新经验缓存
        if self.dones[-1]:
            # 回合结束，清空所有缓存
            self.states = []
            self.actions = []
            self.rewards = []
            self.next_states = []
            self.dones = []
        else:
            # 移除已学习的经验，保留剩余的用于下一次学习
            self.states = self.states[n_step:]
            self.actions = self.actions[n_step:]
            self.rewards = self.rewards[n_step:]
            self.next_states = self.next_states[n_step:]
            self.dones = self.dones[n_step:]

    def save_model(self, path):
        """保存模型参数

        Args:
            path: 保存路径
        """
        torch.save(
            {
                "actor_state_dict": self.actor.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
            },
            path,
        )

    def load_model(self, path):
        """加载模型参数

        Args:
            path: 加载路径
        """
        checkpoint = torch.load(path)
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.critic.load_state_dict(checkpoint["critic_state_dict"])
