#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据插值处理脚本

该脚本用于读取现有数据集，进行插值处理，将数据扩展到10000行，
并保存处理后的结果和可视化对比图。
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import interpolate
import argparse
from pathlib import Path


def read_data(file_path):
    """
    从TXT文件中读取数据
    
    Args:
        file_path (str): 数据文件路径
    
    Returns:
        numpy.ndarray: 读取的数据数组
    """
    try:
        data = np.loadtxt(file_path)
        print(f"成功读取文件: {file_path}")
        print(f"原始数据形状: {data.shape}")
        return data
    except Exception as e:
        print(f"读取文件失败: {e}")
        return None


def interpolate_data(original_data, target_length=10000):
    """
    对数据进行插值处理，扩展到目标长度
    
    Args:
        original_data (numpy.ndarray): 原始数据
        target_length (int): 目标数据长度
    
    Returns:
        numpy.ndarray: 插值后的数据
    """
    # 获取原始数据长度
    original_length = len(original_data)
    
    if original_length >= target_length:
        print(f"原始数据长度({original_length})已经大于或等于目标长度({target_length})")
        return original_data[:target_length]
    
    # 创建原始数据的索引
    original_indices = np.arange(original_length)
    
    # 创建目标数据的索引（等距分布）
    target_indices = np.linspace(0, original_length - 1, target_length)
    
    # 使用样条插值
    # 对于一维数据，我们使用interp1d
    interp_func = interpolate.interp1d(original_indices, original_data, kind='cubic')
    
    # 生成插值后的数据
    interpolated_data = interp_func(target_indices)
    
    print(f"插值完成: 原始{original_length}行 -> 目标{target_length}行")
    
    return interpolated_data


def create_directory(directory_path):
    """
    创建目录（如果不存在）
    
    Args:
        directory_path (str): 目录路径
    """
    Path(directory_path).mkdir(parents=True, exist_ok=True)
    print(f"目录已创建或已存在: {directory_path}")


def save_interpolated_data(data, file_path):
    """
    保存插值后的数据到文件
    
    Args:
        data (numpy.ndarray): 插值后的数据
        file_path (str): 保存文件路径
    """
    try:
        np.savetxt(file_path, data, fmt='%.6f')
        print(f"插值数据已保存到: {file_path}")
    except Exception as e:
        print(f"保存数据失败: {e}")


def plot_comparison(original_data, interpolated_data, file_path):
    """
    绘制原始数据和插值数据的对比图
    
    Args:
        original_data (numpy.ndarray): 原始数据
        interpolated_data (numpy.ndarray): 插值数据
        file_path (str): 图片保存路径
    """
    plt.figure(figsize=(14, 7))
    
    # 绘制原始数据的一部分用于对比（采样显示以避免过于密集）
    sample_rate = max(1, len(original_data) // 500)  # 最多显示500个原始数据点
    plt.scatter(np.arange(len(original_data))[::sample_rate], 
                original_data[::sample_rate], 
                color='blue', 
                alpha=0.7, 
                s=10, 
                label='Original Data (sampled)')
    
    # 绘制插值数据的一部分用于显示
    interp_sample_rate = max(1, len(interpolated_data) // 1000)  # 最多显示1000个插值数据点
    plt.plot(np.arange(len(interpolated_data))[::interp_sample_rate], 
             interpolated_data[::interp_sample_rate], 
             color='red', 
             alpha=0.5, 
             label='Interpolated Data')
    
    plt.title('Original vs Interpolated Data Comparison')
    plt.xlabel('Index')
    plt.ylabel('Value')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    
    try:
        plt.savefig(file_path, dpi=300)
        print(f"对比图已保存到: {file_path}")
    except Exception as e:
        print(f"保存图片失败: {e}")
    
    plt.close()


def main():
    """
    主函数
    """
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='数据插值处理脚本')
    parser.add_argument('--input', 
                        type=str, 
                        default='results/dqn_rewards.txt', 
                        help='输入数据文件路径')
    parser.add_argument('--output_dir', 
                        type=str, 
                        default='插值数据', 
                        help='输出目录路径')
    parser.add_argument('--target_length', 
                        type=int, 
                        default=10000, 
                        help='目标数据行数')
    
    args = parser.parse_args()
    
    # 读取原始数据
    original_data = read_data(args.input)
    if original_data is None:
        print("无法读取数据，程序终止")
        return
    
    # 进行数据插值
    interpolated_data = interpolate_data(original_data, args.target_length)
    
    # 创建输出目录
    create_directory(args.output_dir)
    
    # 获取输入文件名（不包含路径）
    input_filename = os.path.basename(args.input)
    file_name_without_ext = os.path.splitext(input_filename)[0]
    
    # 保存插值后的数据
    output_file_path = os.path.join(args.output_dir, f"{file_name_without_ext}_interpolated.txt")
    save_interpolated_data(interpolated_data, output_file_path)
    
    # 生成对比图
    plot_file_path = os.path.join(args.output_dir, f"{file_name_without_ext}_comparison.png")
    plot_comparison(original_data, interpolated_data, plot_file_path)
    
    print("数据插值处理完成！")


if __name__ == "__main__":
    main()