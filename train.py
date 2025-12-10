import gymnasium as gym
import numpy as np
import time
import os
from drl_test.config import ENV_CONFIG, DQN_CONFIG, TRAIN_CONFIG
from drl_test.algorithms.dqn import DQNAgent
from drl_test.algorithms.ddqn import DDQNAgent
from drl_test.utils.visualization import plot_training_results

def train_agent(agent_class, env, config, num_episodes, max_steps_per_episode, eval_interval=10):
    """训练智能体
    
    Args:
        agent_class: 智能体类（DQNAgent或DDQNAgent）
        env: 环境实例
        config: 算法配置
        num_episodes: 训练回合数
        max_steps_per_episode: 每回合最大步数
        eval_interval: 评估间隔
        
    Returns:
        训练结果字典，包含奖励历史等
    """
    # 获取状态和动作空间大小
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    
    # 初始化智能体
    agent = agent_class(state_size, action_size, config)
    
    # 记录训练数据
    episode_rewards = []
    episode_lengths = []
    eval_rewards = []
    
    print(f"开始训练 {agent_class.__name__}...")
    start_time = time.time()
    
    # 训练循环
    for episode in range(1, num_episodes + 1):
        # 重置环境，注意gymnasium的API变化
        state, _ = env.reset(seed=None)
        total_reward = 0
        steps = 0
        
        # 回合循环
        for step in range(max_steps_per_episode):
            # 选择动作
            action = agent.select_action(state)
            
            # 执行动作，注意gymnasium的API变化
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # 智能体学习
            agent.step(state, action, reward, next_state, done)
            
            # 更新状态和累计奖励
            state = next_state
            total_reward += reward
            steps += 1
            
            # 检查是否结束
            if done:
                break
        
        # 记录结果
        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        
        # 打印进度
        if episode % 10 == 0:
            avg_reward = np.mean(episode_rewards[-10:])
            print(f"回合: {episode}/{num_episodes}, 奖励: {total_reward:.2f}, "
                  f"平均奖励: {avg_reward:.2f}, 探索率: {agent.epsilon:.4f}, "
                  f"步数: {steps}")
        
        # 定期评估
        if episode % eval_interval == 0:
            eval_reward = evaluate_agent(agent, env, num_episodes=5)
            eval_rewards.append((episode, eval_reward))
            print(f"评估结果 (回合 {episode}): 平均奖励 = {eval_reward:.2f}")
    
    # 计算训练时间
    end_time = time.time()
    training_time = end_time - start_time
    print(f"训练完成! 总时间: {training_time:.2f}秒")
    
    # 返回训练结果
    results = {
        'episode_rewards': episode_rewards,
        'episode_lengths': episode_lengths,
        'eval_rewards': eval_rewards,
        'training_time': training_time,
        'agent': agent
    }
    
    # 准备要保存的训练数据
    save_data = {
        'episode_rewards': episode_rewards,
        'episode_lengths': episode_lengths,
        'eval_rewards': eval_rewards,
        'training_time': training_time,
        'algorithm': agent_class.__name__,
        'config': config,
        'num_episodes': num_episodes
    }
    
    return results

def evaluate_agent(agent, env, num_episodes=5):
    """评估智能体性能
    
    Args:
        agent: 要评估的智能体
        env: 环境实例
        num_episodes: 评估回合数
        
    Returns:
        平均奖励
    """
    total_rewards = []
    
    for _ in range(num_episodes):
        state, _ = env.reset(seed=None)
        episode_reward = 0
        
        for _ in range(TRAIN_CONFIG['max_steps_per_episode']):
            # 评估模式下选择动作（无探索）
            action = agent.select_action(state, evaluation=True)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            state = next_state
            
            if done:
                break
        
        total_rewards.append(episode_reward)
    
    return np.mean(total_rewards)

def main():
    """主函数，运行DQN和DDQN训练并比较结果"""
    # 创建结果保存目录
    os.makedirs(TRAIN_CONFIG['save_path'], exist_ok=True)
    
    # 创建环境，注意gymnasium的API变化
    env = gym.make(**ENV_CONFIG)
    
    # 训练DQN智能体
    print("===== 训练 DQN 算法 =====")
    dqn_results = train_agent(
        DQNAgent,
        env,
        DQN_CONFIG,
        TRAIN_CONFIG['num_episodes'],
        TRAIN_CONFIG['max_steps_per_episode'],
        TRAIN_CONFIG['eval_interval']
    )
    
    # 保存DQN模型
    dqn_model_path = os.path.join(TRAIN_CONFIG['save_path'], 'dqn_model.pth')
    dqn_results['agent'].save_model(dqn_model_path)
    print(f"DQN模型已保存至: {dqn_model_path}")
    
    # 训练DDQN智能体
    print("\n===== 训练 DDQN 算法 =====")
    ddqn_results = train_agent(
        DDQNAgent,
        env,
        DQN_CONFIG,  # 使用相同的配置
        TRAIN_CONFIG['num_episodes'],
        TRAIN_CONFIG['max_steps_per_episode'],
        TRAIN_CONFIG['eval_interval']
    )
    
    # 保存DDQN模型
    ddqn_model_path = os.path.join(TRAIN_CONFIG['save_path'], 'ddqn_model.pth')
    ddqn_results['agent'].save_model(ddqn_model_path)
    print(f"DDQN模型已保存至: {ddqn_model_path}")
    
    # 保存DQN训练奖励数据为单列TXT文件
    dqn_rewards_path = os.path.join(TRAIN_CONFIG['save_path'], 'dqn_rewards.txt')
    np.savetxt(dqn_rewards_path, dqn_results['episode_rewards'], fmt='%.2f')
    print(f"DQN训练奖励数据已保存至: {dqn_rewards_path}")
    
    # 保存DDQN训练奖励数据为单列TXT文件
    ddqn_rewards_path = os.path.join(TRAIN_CONFIG['save_path'], 'ddqn_rewards.txt')
    np.savetxt(ddqn_rewards_path, ddqn_results['episode_rewards'], fmt='%.2f')
    print(f"DDQN训练奖励数据已保存至: {ddqn_rewards_path}")
    
    # 绘制并保存收敛图
    print("\n===== 绘制收敛图 =====")
    plot_training_results(dqn_results, 'DQN', TRAIN_CONFIG['save_path'])
    plot_training_results(ddqn_results, 'DDQN', TRAIN_CONFIG['save_path'])
    
    # 比较两种算法
    dqn_avg_reward = np.mean(dqn_results['episode_rewards'][-100:])
    ddqn_avg_reward = np.mean(ddqn_results['episode_rewards'][-100:])
    
    print("\n===== 算法比较 =====")
    print(f"DQN 最后100回合平均奖励: {dqn_avg_reward:.2f}")
    print(f"DDQN 最后100回合平均奖励: {ddqn_avg_reward:.2f}")
    
    if dqn_avg_reward > ddqn_avg_reward:
        print("DQN 表现略好")
    elif ddqn_avg_reward > dqn_avg_reward:
        print("DDQN 表现略好")
    else:
        print("两种算法表现相近")
    
    # 关闭环境
    env.close()

if __name__ == "__main__":
    main()