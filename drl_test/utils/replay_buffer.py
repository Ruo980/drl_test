import numpy as np
import random
from collections import deque

class ReplayBuffer:
    def __init__(self, capacity):
        """初始化经验回放缓冲区
        
        Args:
            capacity: 缓冲区最大容量
        """
        self.memory = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        """向缓冲区添加一条经验
        
        Args:
            state: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            next_state: 下一个状态
            done: 是否结束
        """
        experience = (state, action, reward, next_state, done)
        self.memory.append(experience)
    
    def sample(self, batch_size):
        """随机采样一批经验
        
        Args:
            batch_size: 采样数量
            
        Returns:
            批次状态、动作、奖励、下一个状态和结束标志
        """
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return np.array(states), np.array(actions), np.array(rewards), np.array(next_states), np.array(dones)
    
    def __len__(self):
        """返回缓冲区当前经验数量"""
        return len(self.memory)