# -*- coding: utf-8 -*-
"""
印章鉴伪项目工具函数模块
包含日志、文件处理、数据可视化等通用功能
"""

import os
import json
import time
import random
import logging
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageDraw, ImageFont
import cv2

from config import LOG_CONFIG, DATA_CONFIG


def setup_logging(log_level: str = 'INFO', log_file: Optional[str] = None) -> logging.Logger:
    """
    设置日志配置
    
    Args:
        log_level: 日志级别
        log_file: 日志文件路径（可选）
    
    Returns:
        配置好的logger
    """
    # 创建logger
    logger = logging.getLogger('seal_authentication')
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # 清除已有的handlers
    logger.handlers.clear()
    
    # 创建formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # 控制台handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, log_level.upper()))
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # 文件handler（如果指定）
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def set_random_seed(seed: int = 42):
    """
    设置所有随机种子
    
    Args:
        seed: 随机种子
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(dir_path: str) -> str:
    """
    确保目录存在，如果不存在则创建
    
    Args:
        dir_path: 目录路径
    
    Returns:
        目录路径
    """
    Path(dir_path).mkdir(parents=True, exist_ok=True)
    return dir_path


def save_json(data: Any, file_path: str, indent: int = 2):
    """
    保存数据为JSON文件
    
    Args:
        data: 要保存的数据
        file_path: 文件路径
        indent: 缩进
    """
    ensure_dir(os.path.dirname(file_path))
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def load_json(file_path: str) -> Any:
    """
    加载JSON文件
    
    Args:
        file_path: 文件路径
    
    Returns:
        加载的数据
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def get_file_size(file_path: str) -> str:
    """
    获取文件大小的可读格式
    
    Args:
        file_path: 文件路径
    
    Returns:
        文件大小字符串
    """
    if not os.path.exists(file_path):
        return "File not found"
    
    size = os.path.getsize(file_path)
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024.0:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    """
    计算模型参数数量
    
    Args:
        model: PyTorch模型
    
    Returns:
        (总参数数, 可训练参数数)
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def format_time(seconds: float) -> str:
    """
    格式化时间
    
    Args:
        seconds: 秒数
    
    Returns:
        格式化的时间字符串
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds//60:.0f}m {seconds%60:.0f}s"
    else:
        return f"{seconds//3600:.0f}h {(seconds%3600)//60:.0f}m {seconds%60:.0f}s"


class Timer:
    """
    计时器类
    """
    
    def __init__(self):
        self.start_time = None
        self.end_time = None
    
    def start(self):
        """开始计时"""
        self.start_time = time.time()
    
    def stop(self) -> float:
        """停止计时并返回耗时"""
        self.end_time = time.time()
        return self.elapsed()
    
    def elapsed(self) -> float:
        """获取已耗时"""
        if self.start_time is None:
            return 0.0
        end = self.end_time if self.end_time else time.time()
        return end - self.start_time
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, *args):
        self.stop()


def visualize_image_pair(img1_path: str, img2_path: str, prediction: int, 
                        probability: float, true_label: Optional[int] = None,
                        save_path: Optional[str] = None) -> Optional[np.ndarray]:
    """
    可视化图像对及预测结果
    
    Args:
        img1_path: 第一张图像路径
        img2_path: 第二张图像路径
        prediction: 预测标签
        probability: 预测概率
        true_label: 真实标签（可选）
        save_path: 保存路径（可选）
    
    Returns:
        可视化图像数组
    """
    try:
        # 加载图像
        img1 = Image.open(img1_path).convert('RGB')
        img2 = Image.open(img2_path).convert('RGB')
        
        # 调整图像大小
        size = (224, 224)
        img1 = img1.resize(size)
        img2 = img2.resize(size)
        
        # 创建拼接图像
        combined_width = size[0] * 2 + 20  # 中间留20像素间隔
        combined_height = size[1] + 80  # 底部留80像素显示文本
        
        combined_img = Image.new('RGB', (combined_width, combined_height), (255, 255, 255))
        combined_img.paste(img1, (0, 0))
        combined_img.paste(img2, (size[0] + 20, 0))
        
        # 添加文本信息
        draw = ImageDraw.Draw(combined_img)
        
        try:
            # 尝试使用系统字体
            font = ImageFont.truetype("arial.ttf", 16)
        except:
            # 使用默认字体
            font = ImageFont.load_default()
        
        # 预测信息
        pred_text = f"Prediction: {'Same' if prediction == 0 else 'Different'}"
        prob_text = f"Probability: {probability:.3f}"
        
        # 真实标签信息（如果提供）
        if true_label is not None:
            true_text = f"True Label: {'Same' if true_label == 0 else 'Different'}"
            correct = "✓" if prediction == true_label else "✗"
            result_text = f"Result: {correct}"
        else:
            true_text = ""
            result_text = ""
        
        # 绘制文本
        y_offset = size[1] + 10
        draw.text((10, y_offset), pred_text, fill=(0, 0, 0), font=font)
        draw.text((10, y_offset + 20), prob_text, fill=(0, 0, 0), font=font)
        
        if true_text:
            draw.text((10, y_offset + 40), true_text, fill=(0, 0, 0), font=font)
            color = (0, 128, 0) if prediction == true_label else (255, 0, 0)
            draw.text((10, y_offset + 60), result_text, fill=color, font=font)
        
        # 保存或返回
        if save_path:
            ensure_dir(os.path.dirname(save_path))
            combined_img.save(save_path)
        
        return np.array(combined_img)
        
    except Exception as e:
        print(f"Error visualizing image pair: {e}")
        return None


def plot_training_history(history: Dict[str, List[float]], save_path: str):
    """
    绘制训练历史
    
    Args:
        history: 训练历史字典
        save_path: 保存路径
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 损失曲线
    if 'train_loss' in history and 'val_loss' in history:
        axes[0, 0].plot(history['train_loss'], label='Train Loss')
        axes[0, 0].plot(history['val_loss'], label='Val Loss')
        axes[0, 0].set_title('Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
    
    # 准确率曲线
    if 'train_acc' in history and 'val_acc' in history:
        axes[0, 1].plot(history['train_acc'], label='Train Acc')
        axes[0, 1].plot(history['val_acc'], label='Val Acc')
        axes[0, 1].set_title('Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    
    # F1分数曲线
    if 'train_f1' in history and 'val_f1' in history:
        axes[1, 0].plot(history['train_f1'], label='Train F1')
        axes[1, 0].plot(history['val_f1'], label='Val F1')
        axes[1, 0].set_title('F1 Score')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('F1 Score')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # 学习率曲线
    if 'learning_rate' in history:
        axes[1, 1].plot(history['learning_rate'], label='Learning Rate')
        axes[1, 1].set_title('Learning Rate')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].set_yscale('log')
    
    plt.tight_layout()
    ensure_dir(os.path.dirname(save_path))
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def analyze_data_distribution(data_files: List[str], output_dir: str):
    """
    分析数据分布
    
    Args:
        data_files: 数据文件列表
        output_dir: 输出目录
    """
    ensure_dir(output_dir)
    
    all_pairs = []
    file_stats = {}
    
    for file_path in data_files:
        if not os.path.exists(file_path):
            continue
            
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        file_pairs = []
        if isinstance(data, dict):
            for key, pairs in data.items():
                file_pairs.extend(pairs)
        
        file_stats[os.path.basename(file_path)] = len(file_pairs)
        all_pairs.extend(file_pairs)
    
    # 统计信息
    stats = {
        'total_pairs': len(all_pairs),
        'files_count': len(data_files),
        'file_stats': file_stats,
        'avg_pairs_per_file': len(all_pairs) / len(data_files) if data_files else 0
    }
    
    # 保存统计信息
    save_json(stats, os.path.join(output_dir, 'data_statistics.json'))
    
    # 绘制分布图
    if file_stats:
        plt.figure(figsize=(10, 6))
        files = list(file_stats.keys())
        counts = list(file_stats.values())
        
        plt.bar(files, counts)
        plt.title('Data Distribution Across Files')
        plt.xlabel('Files')
        plt.ylabel('Number of Pairs')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'data_distribution.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"Data analysis completed. Results saved to {output_dir}")
    print(f"Total pairs: {stats['total_pairs']}")
    print(f"Average pairs per file: {stats['avg_pairs_per_file']:.1f}")


def create_model_summary(model: torch.nn.Module, input_size: Tuple[int, ...], 
                        save_path: str) -> Dict[str, Any]:
    """
    创建模型摘要
    
    Args:
        model: PyTorch模型
        input_size: 输入尺寸
        save_path: 保存路径
    
    Returns:
        模型摘要字典
    """
    total_params, trainable_params = count_parameters(model)
    
    # 计算模型大小（MB）
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    model_size_mb = (param_size + buffer_size) / (1024 * 1024)
    
    summary = {
        'model_name': model.__class__.__name__,
        'input_size': input_size,
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'non_trainable_parameters': total_params - trainable_params,
        'model_size_mb': model_size_mb,
        'parameter_size_mb': param_size / (1024 * 1024),
        'buffer_size_mb': buffer_size / (1024 * 1024)
    }
    
    # 保存摘要
    save_json(summary, save_path)
    
    # 打印摘要
    print("\n=== Model Summary ===")
    print(f"Model: {summary['model_name']}")
    print(f"Input size: {summary['input_size']}")
    print(f"Total parameters: {summary['total_parameters']:,}")
    print(f"Trainable parameters: {summary['trainable_parameters']:,}")
    print(f"Model size: {summary['model_size_mb']:.2f} MB")
    
    return summary


def check_gpu_availability() -> Dict[str, Any]:
    """
    检查GPU可用性
    
    Returns:
        GPU信息字典
    """
    gpu_info = {
        'cuda_available': torch.cuda.is_available(),
        'gpu_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'current_device': torch.cuda.current_device() if torch.cuda.is_available() else None,
        'gpu_names': []
    }
    
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            gpu_info['gpu_names'].append(torch.cuda.get_device_name(i))
    
    return gpu_info


if __name__ == '__main__':
    # 测试工具函数
    print("Testing utility functions...")
    
    # 测试GPU信息
    gpu_info = check_gpu_availability()
    print(f"GPU Info: {gpu_info}")
    
    # 测试计时器
    with Timer() as timer:
        time.sleep(1)
    print(f"Timer test: {format_time(timer.elapsed())}")
    
    print("Utility functions test completed.")