#!/usr/bin/env python3
# -*- coding: utf-8 -*-

print("测试交叉验证训练函数开始部分...")

try:
    import sys
    sys.path.append('src')
    
    import torch
    import os
    from config import DATA_CONFIG, TRAIN_CONFIG
    from data_loader import SiameseDataset, create_data_loaders
    from siamese_model import create_siamese_model
    
    print("1. 设置设备...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"   设备: {device}")
    
    print("2. 测试单个fold的数据加载...")
    fold = 0
    data_dir = 'train_data/train_data'
    
    train_json = os.path.join(data_dir, f'train_{fold+1}.json')
    val_json = os.path.join(data_dir, f'val_{fold+1}.json')
    
    print(f"   训练JSON: {train_json}")
    print(f"   验证JSON: {val_json}")
    
    print("3. 创建数据集...")
    train_dataset = SiameseDataset(train_json, data_dir, is_training=True)
    val_dataset = SiameseDataset(val_json, data_dir, is_training=False)
    
    print(f"   训练集大小: {len(train_dataset)}")
    print(f"   验证集大小: {len(val_dataset)}")
    
    print("4. 创建数据加载器...")
    train_loader, val_loader = create_data_loaders(
        train_dataset, val_dataset, 
        batch_size=4,  # 使用更小的批次
        num_workers=0  # 不使用多进程
    )
    
    print(f"   训练批次数: {len(train_loader)}")
    print(f"   验证批次数: {len(val_loader)}")
    
    print("5. 测试数据加载器迭代...")
    train_iter = iter(train_loader)
    batch = next(train_iter)
    img1, img2, labels = batch
    print(f"   批次形状: img1={img1.shape}, img2={img2.shape}, labels={labels.shape}")
    
    print("6. 创建模型...")
    model = create_siamese_model()
    print(f"   模型参数数量: {sum(p.numel() for p in model.parameters())}")
    
    print("7. 移动模型到设备...")
    model = model.to(device)
    print("   模型已移动到设备")
    
    print("8. 测试模型前向传播...")
    img1 = img1.to(device)
    img2 = img2.to(device)
    labels = labels.to(device)
    
    with torch.no_grad():
        outputs = model(img1, img2)
        print(f"   输出形状: {outputs.shape}")
        print(f"   输出值: {outputs}")
    
    print("\n所有测试成功! 问题可能在训练循环中...")
    
except Exception as e:
    print(f"测试失败: {e}")
    import traceback
    traceback.print_exc()