import gymnasium as gym
import numpy as np
import time
import os
from drl_test.config import ENV_CONFIG, A2C_CONFIG, TRAIN_CONFIG
from drl_test.algorithms.a2c import A2CAgent
from drl_test.utils.visualization import plot_training_results


def train_agent(
    agent_class, env, config, num_episodes, max_steps_per_episode, eval_interval=10
):
    """训练智能体

    Args:
        agent_class: 智能体类（A2CAgent）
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
    # 区分离散和连续动作空间
    if hasattr(env.action_space, 'n'):
        action_size = env.action_space.n
    else:
        action_size = env.action_space.shape[0]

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
        # 重置环境
        state, _ = env.reset(seed=None)
        total_reward = 0
        steps = 0

        # 回合循环
        for step in range(max_steps_per_episode):
            # 选择动作
            action = agent.select_action(state)

            # 执行动作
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
            print(
                f"回合: {episode}/{num_episodes}, 奖励: {total_reward:.2f}, "
                f"平均奖励: {avg_reward:.2f}, 步数: {steps}"
            )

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
        "episode_rewards": episode_rewards,
        "episode_lengths": episode_lengths,
        "eval_rewards": eval_rewards,
        "training_time": training_time,
        "agent": agent,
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

        for _ in range(TRAIN_CONFIG["max_steps_per_episode"]):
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
    """主函数，运行A2C训练"""
    # 创建结果保存目录
    os.makedirs(TRAIN_CONFIG["save_path"], exist_ok=True)

    # 创建环境
    env = gym.make(**ENV_CONFIG)

    # 训练A2C智能体
    a2c_results = train_agent(
        agent_class=A2CAgent,
        env=env,
        config=A2C_CONFIG,
        num_episodes=TRAIN_CONFIG["num_episodes"],
        max_steps_per_episode=TRAIN_CONFIG["max_steps_per_episode"],
        eval_interval=TRAIN_CONFIG["eval_interval"],
    )

    # 保存模型
    a2c_model_path = os.path.join(TRAIN_CONFIG["save_path"], "a2c_model.pth")
    a2c_results["agent"].save_model(a2c_model_path)
    print(f"A2C模型已保存到: {a2c_model_path}")

    # 保存奖励数据为TXT文件
    a2c_rewards_path = os.path.join(TRAIN_CONFIG["save_path"], "a2c_rewards.txt")
    np.savetxt(a2c_rewards_path, np.array(a2c_results["episode_rewards"]), fmt="%.2f")
    print(f"A2C奖励数据已保存到: {a2c_rewards_path}")

    # 绘制训练结果
    plot_training_results(
        {"episode_rewards": a2c_results["episode_rewards"]},
        algo_name="A2C",
        save_path=TRAIN_CONFIG["save_path"],
    )
    plot_file_path = os.path.join(TRAIN_CONFIG["save_path"], "a2c_convergence.png")
    print(f"A2C训练结果图已保存到: {plot_file_path}")

    # 比较所有算法（如果有其他算法的数据）
    compare_algorithms()

    # 关闭环境
    env.close()


def compare_algorithms():
    """比较A2C与其他算法的性能"""
    import matplotlib.pyplot as plt

    # 检查是否有其他算法的数据
    algorithms = ["dqn", "ddqn", "a2c"]
    algorithm_data = {}

    for algo in algorithms:
        rewards_path = os.path.join(TRAIN_CONFIG["save_path"], f"{algo}_rewards.txt")
        if os.path.exists(rewards_path):
            rewards = np.loadtxt(rewards_path)
            algorithm_data[algo] = rewards

    if len(algorithm_data) >= 2:
        # 绘制比较图
        plt.figure(figsize=(12, 6))

        colors = {"dqn": "blue", "ddqn": "red", "a2c": "green"}
        labels = {"dqn": "DQN", "ddqn": "DDQN", "a2c": "A2C"}

        for algo, rewards in algorithm_data.items():
            # 绘制滑动平均奖励曲线
            window_size = 20
            if len(rewards) >= window_size:
                moving_avg = np.convolve(
                    rewards, np.ones(window_size) / window_size, mode="valid"
                )
                episodes = np.arange(window_size, len(rewards) + 1)
                plt.plot(episodes, moving_avg, color=colors[algo], label=labels[algo])

        plt.title("Algorithm Comparison: Moving Average Reward")
        plt.xlabel("Episode")
        plt.ylabel("Moving Average Reward")
        plt.grid(True)
        plt.legend()

        # 保存比较图
        compare_path = os.path.join(
            TRAIN_CONFIG["save_path"], "dqn_vs_ddqn_vs_a2c_comparison.png"
        )
        plt.savefig(compare_path)
        print(f"算法比较图已保存到: {compare_path}")
        plt.close()


if __name__ == "__main__":
    main()
