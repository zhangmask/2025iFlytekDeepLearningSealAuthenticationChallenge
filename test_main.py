#!/usr/bin/env python3
# -*- coding: utf-8 -*-

print("开始测试main函数...")

try:
    import sys
    sys.path.append('src')
    
    print("1. 导入训练脚本...")
    import siamese_train
    print("   训练脚本导入成功")
    
    print("2. 测试参数解析...")
    import argparse
    parser = argparse.ArgumentParser(description='孪生网络印章鉴伪训练')
    parser.add_argument('--mode', type=str, choices=['cv', 'final', 'both'], default='cv',
                       help='训练模式: cv(交叉验证), final(最终训练), both(两者都做)')
    parser.add_argument('--epochs', type=str, default='5', help='训练轮数')
    parser.add_argument('--data_dir', type=str, default='train_data/train_data', help='数据目录')
    
    # 模拟命令行参数
    test_args = ['--mode', 'cv', '--epochs', '5']
    args = parser.parse_args(test_args)
    print(f"   参数解析成功: mode={args.mode}, epochs={args.epochs}")
    
    print("3. 测试设置随机种子...")
    siamese_train.set_seed(42)
    print("   随机种子设置成功")
    
    print("4. 测试创建输出目录...")
    import os
    from config import DATA_CONFIG
    os.makedirs(DATA_CONFIG['output_dir'], exist_ok=True)
    print(f"   输出目录创建成功: {DATA_CONFIG['output_dir']}")
    
    print("5. 测试数据目录检查...")
    data_dir = args.data_dir
    print(f"   数据目录: {data_dir}")
    print(f"   数据目录存在: {os.path.exists(data_dir)}")
    
    if os.path.exists(data_dir):
        for fold in range(6):
            train_json = os.path.join(data_dir, f'train_{fold+1}.json')
            val_json = os.path.join(data_dir, f'val_{fold+1}.json')
            print(f"   Fold {fold+1}: train={os.path.exists(train_json)}, val={os.path.exists(val_json)}")
    
    print("\n所有测试成功!")
    
except Exception as e:
    print(f"测试失败: {e}")
    import traceback
    traceback.print_exc()