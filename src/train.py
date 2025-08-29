# -*- coding: utf-8 -*-
"""
印章鉴伪模型训练脚本
实现RepViT模型的训练、交叉验证和模型保存
"""

import os
import sys
import time
import random
import argparse
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
import numpy as np
from tqdm import tqdm

# 添加submit目录到路径，以便导入模型
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'submit', 'submit'))
from model import model_class

from config import TRAIN_CONFIG, MODEL_CONFIG, DATA_CONFIG, LOG_CONFIG
from data_loader import get_cross_validation_splits, get_data_loaders


class SealAuthenticationModel(nn.Module):
    """
    印章鉴伪模型，基于RepViT架构
    修改输入层以适应拼接后的图像对（宽度翻倍）
    """
    
    def __init__(self, num_classes=2, distillation=False):
        super(SealAuthenticationModel, self).__init__()
        
        # 使用原始RepViT模型
        self.backbone = model_class(num_classes=num_classes, distillation=distillation)
        
        # 修改第一层以适应拼接后的图像（宽度翻倍）
        # 原始输入: (B, 3, H, W*2) -> 需要先处理成合适的尺寸
        self.input_adapter = nn.Sequential(
            nn.Conv2d(3, 3, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(3),
            nn.GELU()
        )
    
    def forward(self, x):
        # x shape: (B, 3, H, W*2) - 拼接后的图像对
        
        # 通过输入适配器
        x = self.input_adapter(x)
        
        # 通过RepViT backbone
        x = self.backbone(x)
        
        return x


def set_seed(seed: int):
    """
    设置随机种子
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_optimizer(model: nn.Module, config: Dict) -> optim.Optimizer:
    """
    创建优化器
    """
    if config['optimizer'].lower() == 'adamw':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
    elif config['optimizer'].lower() == 'sgd':
        optimizer = optim.SGD(
            model.parameters(),
            lr=config['learning_rate'],
            momentum=0.9,
            weight_decay=config['weight_decay']
        )
    else:
        raise ValueError(f"Unsupported optimizer: {config['optimizer']}")
    
    return optimizer


def create_scheduler(optimizer: optim.Optimizer, config: Dict, num_epochs: int):
    """
    创建学习率调度器
    """
    if config['scheduler'].lower() == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)
    elif config['scheduler'].lower() == 'step':
        scheduler = StepLR(optimizer, step_size=30, gamma=0.1)
    else:
        scheduler = None
    
    return scheduler


def calculate_metrics(predictions: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    """
    计算评估指标
    """
    # 转换为numpy数组
    pred_np = predictions.cpu().numpy()
    target_np = targets.cpu().numpy()
    
    # 计算混淆矩阵元素
    tp = ((pred_np == 1) & (target_np == 1)).sum()
    fp = ((pred_np == 1) & (target_np == 0)).sum()
    fn = ((pred_np == 0) & (target_np == 1)).sum()
    tn = ((pred_np == 0) & (target_np == 0)).sum()
    
    # 计算指标
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0.0
    
    return {
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'accuracy': accuracy
    }


def train_epoch(model: nn.Module, train_loader, criterion, optimizer, device: str) -> Dict[str, float]:
    """
    训练一个epoch
    """
    model.train()
    
    total_loss = 0.0
    all_predictions = []
    all_targets = []
    
    pbar = tqdm(train_loader, desc='Training')
    for batch_idx, (images, targets) in enumerate(pbar):
        images = images.to(device)
        targets = targets.to(device)
        
        # 前向传播
        optimizer.zero_grad()
        outputs = model(images)
        
        # 处理知识蒸馏输出
        if isinstance(outputs, tuple):
            loss = criterion(outputs[0], targets) + criterion(outputs[1], targets)
            predictions = torch.argmax(outputs[0], dim=1)
        else:
            loss = criterion(outputs, targets)
            predictions = torch.argmax(outputs, dim=1)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 统计
        total_loss += loss.item()
        all_predictions.append(predictions)
        all_targets.append(targets)
        
        # 更新进度条
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    # 计算整体指标
    all_predictions = torch.cat(all_predictions)
    all_targets = torch.cat(all_targets)
    metrics = calculate_metrics(all_predictions, all_targets)
    metrics['loss'] = total_loss / len(train_loader)
    
    return metrics


def validate_epoch(model: nn.Module, val_loader, criterion, device: str) -> Dict[str, float]:
    """
    验证一个epoch
    """
    model.eval()
    
    total_loss = 0.0
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc='Validation')
        for batch_idx, (images, targets) in enumerate(pbar):
            images = images.to(device)
            targets = targets.to(device)
            
            # 前向传播
            outputs = model(images)
            
            # 处理知识蒸馏输出
            if isinstance(outputs, tuple):
                loss = criterion(outputs[0], targets) + criterion(outputs[1], targets)
                predictions = torch.argmax(outputs[0], dim=1)
            else:
                loss = criterion(outputs, targets)
                predictions = torch.argmax(outputs, dim=1)
            
            # 统计
            total_loss += loss.item()
            all_predictions.append(predictions)
            all_targets.append(targets)
            
            # 更新进度条
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    # 计算整体指标
    all_predictions = torch.cat(all_predictions)
    all_targets = torch.cat(all_targets)
    metrics = calculate_metrics(all_predictions, all_targets)
    metrics['loss'] = total_loss / len(val_loader)
    
    return metrics


def train_fold(fold_idx: int, train_files: List[str], val_files: List[str], config: Dict) -> Dict[str, float]:
    """
    训练单个fold
    """
    print(f"\n=== Training Fold {fold_idx + 1} ===")
    
    # 设置设备
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 创建数据加载器
    train_loader, val_loader = get_data_loaders(train_files, val_files)
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # 创建模型
    model = SealAuthenticationModel(num_classes=config['num_classes'])
    model = model.to(device)
    
    # 创建损失函数
    criterion = nn.CrossEntropyLoss()
    
    # 创建优化器和调度器
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config, config['num_epochs'])
    
    # 训练循环
    best_f1 = 0.0
    best_model_state = None
    
    for epoch in range(config['num_epochs']):
        print(f"\nEpoch {epoch + 1}/{config['num_epochs']}")
        
        # 训练
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # 验证
        val_metrics = validate_epoch(model, val_loader, criterion, device)
        
        # 更新学习率
        if scheduler:
            scheduler.step()
        
        # 打印指标
        print(f"Train - Loss: {train_metrics['loss']:.4f}, F1: {train_metrics['f1_score']:.4f}, Acc: {train_metrics['accuracy']:.4f}")
        print(f"Val   - Loss: {val_metrics['loss']:.4f}, F1: {val_metrics['f1_score']:.4f}, Acc: {val_metrics['accuracy']:.4f}")
        
        # 保存最佳模型
        if val_metrics['f1_score'] > best_f1:
            best_f1 = val_metrics['f1_score']
            best_model_state = model.state_dict().copy()
            print(f"New best F1: {best_f1:.4f}")
        
        # 早停检查（可选）
        if epoch > 20 and val_metrics['f1_score'] < best_f1 - 0.05:
            print("Early stopping triggered")
            break
    
    # 返回最佳验证指标
    return {'best_f1': best_f1, 'model_state': best_model_state}


def cross_validation_training(config: Dict):
    """
    执行交叉验证训练
    """
    print("Starting cross-validation training...")
    
    # 获取交叉验证分割
    splits = get_cross_validation_splits()
    print(f"Generated {len(splits)} cross-validation splits")
    
    # 存储每个fold的结果
    fold_results = []
    
    for fold_idx, (train_files, val_files) in enumerate(splits):
        # 训练当前fold
        fold_result = train_fold(fold_idx, train_files, val_files, config)
        fold_results.append(fold_result)
        
        print(f"Fold {fold_idx + 1} best F1: {fold_result['best_f1']:.4f}")
    
    # 计算平均性能
    avg_f1 = np.mean([result['best_f1'] for result in fold_results])
    std_f1 = np.std([result['best_f1'] for result in fold_results])
    
    print(f"\n=== Cross-Validation Results ===")
    print(f"Average F1: {avg_f1:.4f} ± {std_f1:.4f}")
    
    # 选择最佳fold的模型
    best_fold_idx = np.argmax([result['best_f1'] for result in fold_results])
    best_model_state = fold_results[best_fold_idx]['model_state']
    
    print(f"Best fold: {best_fold_idx + 1} with F1: {fold_results[best_fold_idx]['best_f1']:.4f}")
    
    return best_model_state, avg_f1


def final_training(config: Dict):
    """
    使用全部数据进行最终训练
    """
    print("\n=== Final Training on All Data ===")
    
    # 设置设备
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    
    # 获取所有数据文件
    data_dir = DATA_CONFIG['train_data_dir']
    all_files = []
    for i in range(1, 7):
        train_file = os.path.join(data_dir, f'train_{i}.json')
        val_file = os.path.join(data_dir, f'val_{i}.json')
        if os.path.exists(train_file):
            all_files.append(train_file)
        if os.path.exists(val_file):
            all_files.append(val_file)
    
    # 创建数据加载器（使用所有数据作为训练集）
    train_loader, _ = get_data_loaders(all_files, [])
    
    # 创建模型
    model = SealAuthenticationModel(num_classes=config['num_classes'])
    model = model.to(device)
    
    # 创建损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config, config['num_epochs'] // 2)  # 减少训练轮数
    
    # 训练循环
    for epoch in range(config['num_epochs'] // 2):
        print(f"\nEpoch {epoch + 1}/{config['num_epochs'] // 2}")
        
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device)
        
        if scheduler:
            scheduler.step()
        
        print(f"Train - Loss: {train_metrics['loss']:.4f}, F1: {train_metrics['f1_score']:.4f}, Acc: {train_metrics['accuracy']:.4f}")
    
    return model.state_dict()


def main():
    parser = argparse.ArgumentParser(description='Train Seal Authentication Model')
    parser.add_argument('--mode', choices=['cv', 'final', 'both'], default='both',
                       help='Training mode: cv (cross-validation), final (final training), both')
    parser.add_argument('--epochs', type=int, default=TRAIN_CONFIG['num_epochs'],
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=TRAIN_CONFIG['batch_size'],
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=TRAIN_CONFIG['learning_rate'],
                       help='Learning rate')
    
    args = parser.parse_args()
    
    # 设置随机种子
    set_seed(TRAIN_CONFIG['seed'])
    
    # 更新配置
    config = TRAIN_CONFIG.copy()
    config.update({
        'num_epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'num_classes': MODEL_CONFIG['num_classes']
    })
    
    print("=== Seal Authentication Model Training ===")
    print(f"Configuration: {config}")
    
    # 创建输出目录
    os.makedirs(DATA_CONFIG['output_dir'], exist_ok=True)
    
    if args.mode in ['cv', 'both']:
        # 交叉验证训练
        best_cv_model, avg_f1 = cross_validation_training(config)
        
        # 保存交叉验证最佳模型
        cv_model_path = os.path.join(DATA_CONFIG['output_dir'], 'best_cv_model.pth')
        torch.save(best_cv_model, cv_model_path)
        print(f"Best CV model saved to: {cv_model_path}")
    
    if args.mode in ['final', 'both']:
        # 最终训练
        final_model_state = final_training(config)
        
        # 保存最终模型到提交目录
        final_model_path = DATA_CONFIG['model_path']
        torch.save(final_model_state, final_model_path)
        print(f"Final model saved to: {final_model_path}")
    
    print("Training completed!")


if __name__ == '__main__':
    main()