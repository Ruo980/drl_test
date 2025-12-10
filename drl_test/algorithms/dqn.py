import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from drl_test.utils.replay_buffer import ReplayBuffer

class QNetwork(nn.Module):
    """Q网络模型，用于估计动作价值"""
    def __init__(self, state_size, action_size, hidden_size=64):
        super(QNetwork, self).__init__()
        # 定义神经网络层
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, action_size)
    
    def forward(self, state):
        """前向传播，返回每个动作的Q值
        
        Args:
            state: 当前状态
            
        Returns:
            每个动作的Q值
        """
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

class DQNAgent:
    """DQN代理，实现DQN算法的核心逻辑"""
    def __init__(self, state_size, action_size, config):
        """初始化DQN代理
        
        Args:
            state_size: 状态空间大小
            action_size: 动作空间大小
            config: 配置参数字典
        """
        self.state_size = state_size
        self.action_size = action_size
        self.config = config
        
        # 创建在线网络和目标网络
        self.policy_net = QNetwork(state_size, action_size)
        self.target_net = QNetwork(state_size, action_size)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # 目标网络设置为评估模式
        
        # 定义优化器
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=config['learning_rate'])
        
        # 初始化经验回放缓冲区
        self.memory = ReplayBuffer(config['memory_capacity'])
        
        # 初始化探索参数
        self.epsilon = config['epsilon_start']
        
        # 计数器，用于更新目标网络
        self.update_counter = 0
    
    def select_action(self, state, evaluation=False):
        """根据当前策略选择动作
        
        Args:
            state: 当前状态
            evaluation: 是否为评估模式（不探索）
            
        Returns:
            选择的动作
        """
        # 评估模式下不进行探索
        if evaluation:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                q_values = self.policy_net(state_tensor)
                return np.argmax(q_values.cpu().numpy())
        
        # ε-贪婪策略
        if np.random.random() < self.epsilon:
            # 随机选择动作（探索）
            return np.random.choice(self.action_size)
        else:
            # 根据Q值选择动作（利用）
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                q_values = self.policy_net(state_tensor)
                return np.argmax(q_values.cpu().numpy())
    
    def step(self, state, action, reward, next_state, done):
        """记录一步经验并学习
        
        Args:
            state: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            next_state: 下一个状态
            done: 是否结束
        """
        # 将经验添加到回放缓冲区
        self.memory.push(state, action, reward, next_state, done)
        
        # 经验足够时进行学习
        if len(self.memory) >= self.config['batch_size']:
            self.learn()
    
    def learn(self):
        """从经验回放缓冲区中采样并更新网络参数"""
        # 从缓冲区中采样批次
        states, actions, rewards, next_states, dones = self.memory.sample(self.config['batch_size'])
        
        # 转换为PyTorch张量
        states_tensor = torch.FloatTensor(states)
        actions_tensor = torch.LongTensor(actions).unsqueeze(1)
        rewards_tensor = torch.FloatTensor(rewards)
        next_states_tensor = torch.FloatTensor(next_states)
        dones_tensor = torch.FloatTensor(dones)
        
        # 计算当前Q值
        current_q = self.policy_net(states_tensor).gather(1, actions_tensor).squeeze(1)
        
        # 使用目标网络计算下一状态的最大Q值
        with torch.no_grad():
            next_q = self.target_net(next_states_tensor).max(1)[0]
            # 计算目标Q值
            target_q = rewards_tensor + (1 - dones_tensor) * self.config['gamma'] * next_q
        
        # 计算损失
        loss = F.mse_loss(current_q, target_q)
        
        # 反向传播和优化
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # 更新目标网络
        self.update_counter += 1
        if self.update_counter % self.config['target_update_interval'] == 0:
            # 软更新目标网络
            target_net_state_dict = self.target_net.state_dict()
            policy_net_state_dict = self.policy_net.state_dict()
            for key in policy_net_state_dict:
                target_net_state_dict[key] = policy_net_state_dict[key] * self.config['tau'] + \
                                          target_net_state_dict[key] * (1 - self.config['tau'])
            self.target_net.load_state_dict(target_net_state_dict)
        
        # 衰减探索率
        self.epsilon = max(self.config['epsilon_end'], self.epsilon * self.config['epsilon_decay'])
    
    def save_model(self, path):
        """保存模型参数
        
        Args:
            path: 保存路径
        """
        torch.save(self.policy_net.state_dict(), path)
    
    def load_model(self, path):
        """加载模型参数
        
        Args:
            path: 加载路径
        """
        self.policy_net.load_state_dict(torch.load(path))
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()