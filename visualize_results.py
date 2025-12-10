import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from drl_test.config import TRAIN_CONFIG


# 学术规范颜色配置 - 使用莫兰迪色系（高级灰调色彩）
ALGORITHM_COLORS = {
    "DQN": "#3498DB",  # 莫兰迪蓝
    "DDQN": "#27AE60",  # 莫兰迪绿
    "A2C": "#E74C3C",  # 莫兰迪红
}


def plot_single_dataset(file_path, algorithm_name, save_dir=None):
    """
    从TXT文件中读取训练奖励数据并绘制单条曲线

    Args:
        file_path: TXT文件路径
        algorithm_name: 算法名称（如DQN或DDQN）
        save_dir: 保存图表的目录，如果为None则不保存
    """
    # 读取TXT文件中的单列数据
    episode_rewards = np.loadtxt(file_path)

    # 输出max reward和average reward到终端
    max_reward = np.max(episode_rewards) if episode_rewards.size > 0 else 0
    avg_reward = (
        np.mean(episode_rewards[-100:])
        if episode_rewards.size >= 100
        else np.mean(episode_rewards)
    )
    print(f"{algorithm_name} - Max Reward: {max_reward:.2f}")
    print(f"{algorithm_name} - Average Reward (last 100 episodes): {avg_reward:.2f}")

    # 设置学术顶会样式
    plt.style.use("default")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 13,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 18,
            "axes.linewidth": 1.2,
        }
    )

    # 创建画布
    plt.figure(figsize=(12, 6))
    ax = plt.gca()

    # 计算滑动平均奖励（使用卷积进行平滑）
    window_size = 200  # 与参考代码保持一致的窗口大小
    if window_size < len(episode_rewards):
        smoothed_rewards = np.convolve(
            episode_rewards, np.ones(window_size) / window_size, mode="valid"
        )
    else:
        smoothed_rewards = episode_rewards

    # 绘制滑动平均曲线（只显示一条线）
    if window_size < len(episode_rewards):
        x_values = np.arange(window_size - 1, len(episode_rewards))
        plt.plot(
            x_values,
            smoothed_rewards,
            color=ALGORITHM_COLORS.get(algorithm_name, "#2C3E50"),
            linewidth=2.2,
            alpha=0.8,
        )
    else:
        x_values = np.arange(len(episode_rewards))
        plt.plot(
            x_values,
            episode_rewards,
            color=ALGORITHM_COLORS.get(algorithm_name, "#2C3E50"),
            linewidth=2.2,
            alpha=0.8,
        )

    # 坐标轴格式化 - 学术规范
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    ax.ticklabel_format(axis="y", style="plain")
    ax.xaxis.get_offset_text().set_fontsize(9)
    ax.grid(True, alpha=0.25, linestyle="-", linewidth=0.5)

    # 设置坐标轴刻度 - 学术规范样式
    ax.tick_params(axis="both", which="major", direction="in", length=5, width=1.0)
    ax.tick_params(axis="both", which="minor", direction="in", length=3, width=0.5)
    ax.minorticks_on()  # 启用次要刻度

    # 设置横纵坐标与参考代码保持一致
    ax.set_xlabel("Training Episodes", fontweight="normal", fontsize=12)
    ax.set_ylabel("Average Return", fontweight="normal", fontsize=12)
    ax.set_title(
        f"{algorithm_name} Training Convergence - CartPole-v1",
        fontsize=12,
        fontweight="bold",
        pad=15,
    )

    # 保存图表
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(
            save_dir, f"{algorithm_name.lower()}_visualization.png"
        )
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"图表已保存至: {save_path}")

    # 显示图表
    plt.show()


def main():
    """
    主函数，支持通过命令行参数指定要可视化的数据集
    """
    parser = argparse.ArgumentParser(description="可视化强化学习训练结果")
    parser.add_argument(
        "--dataset",
        choices=["dqn", "ddqn", "a2c"],
        default="ddqn",
        help="指定要可视化的数据集 (dqn、ddqn 或 a2c)",
    )
    parser.add_argument(
        "--file_path",
        type=str,
        default=None,
        help="指定数据文件的路径，默认为results目录下对应算法的rewards.txt",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=TRAIN_CONFIG["save_path"],
        help="指定图表保存目录，默认为config中配置的保存路径",
    )

    args = parser.parse_args()

    # 如果没有指定文件路径，则使用默认路径
    if args.file_path is None:
        file_path = os.path.join(
            TRAIN_CONFIG["save_path"], f"{args.dataset}_rewards.txt"
        )
    else:
        file_path = args.file_path

    # 验证文件是否存在
    if not os.path.exists(file_path):
        print(f"错误：找不到文件 {file_path}")
        return

    # 可视化指定的数据集
    algorithm_name = args.dataset.upper()  # 转换为大写，如DQN或DDQN
    print(f"正在可视化 {algorithm_name} 的训练结果...")
    plot_single_dataset(file_path, algorithm_name, args.save_dir)


if __name__ == "__main__":
    main()


# 保留用于兼容性的函数名，但内部调用新的函数
def plot_training_results_from_file(file_path, save_dir=None):
    """兼容函数，调用新的单数据集绘制函数"""
    # 尝试从文件路径推断算法名称
    if "dqn" in file_path.lower():
        algorithm = "DQN"
    elif "ddqn" in file_path.lower():
        algorithm = "DDQN"
    else:
        algorithm = "Unknown"
    plot_single_dataset(file_path, algorithm, save_dir)


# 保留用于兼容性的比较函数，但内部提示用户使用其他方式
def compare_algorithms_from_files(dqn_file, ddqn_file, save_dir=None):
    """兼容函数，提示用户使用单独的可视化"""
    print("提示：当前版本已改为单独可视化每个数据集。请分别可视化DQN和DDQN的结果。")
    print(f"建议运行: python visualize_results.py --dataset dqn --file_path {dqn_file}")
    print(
        f"然后运行: python visualize_results.py --dataset ddqn --file_path {ddqn_file}"
    )
