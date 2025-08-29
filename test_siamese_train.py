#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
孪生网络训练测试脚本
用于验证新的孪生网络架构能否提升F1-score
"""

import os
import sys
import torch

# 添加src目录到Python路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from siamese_train import train_fold

def main():
    """主函数：启动孪生网络训练"""
    print("开始孪生网络训练测试...")
    
    # 检查CUDA可用性
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 设置训练参数
    fold_idx = 0  # 使用第1折进行测试（索引从0开始）
    data_dir = "train_data/train_data"  # 数据目录
    train_json = os.path.join(data_dir, "train_1.json")
    val_json = os.path.join(data_dir, "val_1.json")
    num_epochs = 10  # 测试用较少的epoch
    
    # 检查数据文件是否存在
    if not os.path.exists(train_json):
        print(f"训练数据文件不存在: {train_json}")
        return False
    if not os.path.exists(val_json):
        print(f"验证数据文件不存在: {val_json}")
        return False
    
    try:
        print(f"开始训练第{fold_idx+1}折...")
        print(f"训练数据: {train_json}")
        print(f"验证数据: {val_json}")
        print(f"数据目录: {data_dir}")
        print(f"训练轮数: {num_epochs}")
        
        # 调用训练函数
        best_f1, history = train_fold(fold_idx, train_json, val_json, data_dir, num_epochs, device)
        print(f"第{fold_idx+1}折训练完成！最佳F1-score: {best_f1:.4f}")
        
    except Exception as e:
        print(f"训练过程中出现错误: {e}")
        import traceback
        print("完整错误堆栈:")
        traceback.print_exc()
        return False
    
    print("孪生网络训练测试完成！")
    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\n训练成功完成，请检查输出的模型文件和日志。")
    else:
        print("\n训练失败，请检查错误信息。")