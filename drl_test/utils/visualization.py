import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os

def plot_training_results(results, algo_name, save_path=None):
    """绘制训练结果收敛图
    
    Args:
        results: 包含训练结果的字典，必须包含 'episode_rewards' 键
        algo_name: 算法名称，用于标题显示
        save_path: 保存图片的路径，如果为None则不保存
    """
    # 设置美观的样式
    sns.set_style("whitegrid")
    plt.figure(figsize=(12, 6))
    
    # 绘制原始奖励曲线
    episodes = range(1, len(results['episode_rewards']) + 1)
    plt.plot(episodes, results['episode_rewards'], label='Episode Reward', 
             color='blue', alpha=0.3, linewidth=1)
    
    # 绘制滑动平均奖励曲线（更平滑）
    window_size = min(10, len(results['episode_rewards']))
    if window_size > 1:
        smoothed_rewards = pd.Series(results['episode_rewards']).rolling(window=window_size).mean()
        plt.plot(episodes, smoothed_rewards, label=f'{window_size}-Episode Average', 
                 color='red', linewidth=2)
    
    # 设置图表属性
    plt.title(f'{algo_name} Training Convergence - CartPole-v1', fontsize=16)
    plt.xlabel('Episode', fontsize=14)
    plt.ylabel('Reward', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 添加一些统计信息
    max_reward = max(results['episode_rewards'])
    avg_reward = np.mean(results['episode_rewards'])
    plt.axhline(y=max_reward, color='green', linestyle='--', alpha=0.7, 
                label=f'Max Reward: {max_reward:.2f}')
    plt.axhline(y=avg_reward, color='orange', linestyle='--', alpha=0.7, 
                label=f'Average Reward: {avg_reward:.2f}')
    
    plt.legend(fontsize=10)
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        file_name = f'{algo_name.lower()}_convergence.png'
        plt.savefig(os.path.join(save_path, file_name), dpi=300, bbox_inches='tight')
        print(f'收敛图已保存至: {os.path.join(save_path, file_name)}')
    
    # 显示图表
    plt.show()