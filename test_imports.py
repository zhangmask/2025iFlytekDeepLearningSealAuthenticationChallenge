#!/usr/bin/env python3
# -*- coding: utf-8 -*-

print("开始测试导入...")

try:
    print("1. 导入基础库...")
    import os
    import sys
    import json
    import numpy as np
    from collections import defaultdict
    print("   基础库导入成功")
    
    print("2. 导入PyTorch...")
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader
    print("   PyTorch导入成功")
    
    print("3. 导入其他库...")
    from tqdm import tqdm
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    print("   其他库导入成功")
    
    print("4. 导入自定义模块...")
    sys.path.append('src')
    
    print("   导入data_loader...")
    from data_loader import load_data_from_json, SiameseSealDataset, get_transforms, balance_dataset
    print("   data_loader导入成功")
    
    print("   导入siamese_model...")
    from siamese_model import create_siamese_model, CombinedLoss
    print("   siamese_model导入成功")
    
    print("5. 测试设备...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"   使用设备: {device}")
    
    print("\n所有导入测试成功!")
    
except Exception as e:
    print(f"导入失败: {e}")
    import traceback
    traceback.print_exc()