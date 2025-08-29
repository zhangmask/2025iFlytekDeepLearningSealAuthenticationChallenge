#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试数据加载器和模型前向传播
"""

import torch
import sys
import os
sys.path.append('src')

from data_loader import load_data_from_json, balance_dataset, SiameseSealDataset, get_transforms
from siamese_model import create_siamese_model
from torch.utils.data import DataLoader

def test_dataloader_and_model():
    """测试数据加载器和模型"""
    print("开始测试数据加载器和模型...")
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 数据目录
    data_dir = 'data'
    train_json = os.path.join(data_dir, 'train_1.json')
    
    if not os.path.exists(train_json):
        print(f"训练数据文件不存在: {train_json}")
        return
    
    print("1. 测试数据加载...")
    # 获取数据变换
    train_transform, _ = get_transforms()
    
    # 加载数据
    train_pairs = load_data_from_json(train_json, data_dir)
    print(f"原始数据对数量: {len(train_pairs)}")
    
    # 平衡数据（使用较小的样本数进行测试）
    train_pairs = balance_dataset(train_pairs, max_samples_per_class=100)
    print(f"平衡后数据对数量: {len(train_pairs)}")
    
    # 创建数据集
    train_dataset = SiameseSealDataset(data_dir, samples=train_pairs, transform=train_transform)
    print(f"数据集大小: {len(train_dataset)}")
    
    # 创建数据加载器（使用小批次进行测试）
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=0, pin_memory=True)
    print(f"数据加载器创建成功，批次数: {len(train_loader)}")
    
    print("2. 测试数据加载器迭代...")
    try:
        # 测试获取一个批次
        for i, (img1, img2, targets) in enumerate(train_loader):
            print(f"批次 {i+1}: img1.shape={img1.shape}, img2.shape={img2.shape}, targets.shape={targets.shape}")
            if i >= 2:  # 只测试前3个批次
                break
        print("数据加载器测试成功！")
    except Exception as e:
        print(f"数据加载器测试失败: {e}")
        return
    
    print("3. 测试模型创建...")
    try:
        model = create_siamese_model(num_classes=2, pretrained=True)
        print(f"模型创建成功，参数数量: {sum(p.numel() for p in model.parameters())}")
        
        model = model.to(device)
        print("模型移动到设备成功")
    except Exception as e:
        print(f"模型创建失败: {e}")
        return
    
    print("4. 测试模型前向传播...")
    try:
        model.eval()
        with torch.no_grad():
            # 获取一个批次进行测试
            img1, img2, targets = next(iter(train_loader))
            img1, img2, targets = img1.to(device), img2.to(device), targets.to(device)
            
            print(f"输入张量: img1.shape={img1.shape}, img2.shape={img2.shape}")
            
            # 前向传播
            outputs = model(img1, img2)
            print(f"输出张量: outputs.shape={outputs.shape}")
            print(f"输出值范围: [{outputs.min().item():.4f}, {outputs.max().item():.4f}]")
            
        print("模型前向传播测试成功！")
    except Exception as e:
        print(f"模型前向传播测试失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n所有测试通过！数据加载器和模型工作正常。")

if __name__ == '__main__':
    test_dataloader_and_model()