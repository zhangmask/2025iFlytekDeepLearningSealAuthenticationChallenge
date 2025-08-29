import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
import os
import json
import time
from tqdm import tqdm
import argparse
from collections import defaultdict
import matplotlib.pyplot as plt

from siamese_model import create_siamese_model, CombinedLoss
from data_loader import SiameseSealDataset, get_data_loaders, get_transforms, balance_dataset, get_cross_validation_splits, load_data_from_json
from config import *

def set_seed(seed=42):
    """设置随机种子"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class EarlyStopping:
    """早停机制"""
    def __init__(self, patience=10, min_delta=0.001, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_score = None
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, score, model):
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(model)
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                if self.restore_best_weights:
                    model.load_state_dict(self.best_weights)
                return True
        else:
            self.best_score = score
            self.counter = 0
            self.save_checkpoint(model)
        return False
    
    def save_checkpoint(self, model):
        self.best_weights = model.state_dict().copy()

class WarmupCosineScheduler:
    """带预热的余弦退火学习率调度器"""
    def __init__(self, optimizer, warmup_epochs, total_epochs, base_lr, min_lr=1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.current_epoch = 0
        
    def step(self):
        if self.current_epoch < self.warmup_epochs:
            # 预热阶段
            lr = self.base_lr * (self.current_epoch + 1) / self.warmup_epochs
        else:
            # 余弦退火阶段
            progress = (self.current_epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (1 + np.cos(np.pi * progress))
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        
        self.current_epoch += 1
        return lr

def create_optimizer(model, learning_rate=1e-3, weight_decay=1e-4):
    """创建优化器"""
    # 分别设置不同层的学习率
    backbone_params = []
    other_params = []
    
    for name, param in model.named_parameters():
        if 'backbone' in name:
            backbone_params.append(param)
        else:
            other_params.append(param)
    
    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': learning_rate * 0.1},  # backbone使用较小学习率
        {'params': other_params, 'lr': learning_rate}
    ], weight_decay=weight_decay)
    
    return optimizer

def calculate_metrics(predictions, targets, threshold=0.5):
    """计算评估指标"""
    pred_binary = (predictions > threshold).astype(int)
    
    accuracy = accuracy_score(targets, pred_binary)
    precision = precision_score(targets, pred_binary, zero_division=0)
    recall = recall_score(targets, pred_binary, zero_division=0)
    f1 = f1_score(targets, pred_binary, zero_division=0)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }

def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """训练一个epoch"""
    print(f"train_epoch函数开始执行，epoch={epoch+1}")
    model.train()
    total_loss = 0
    total_contrastive_loss = 0
    total_focal_loss = 0
    all_predictions = []
    all_targets = []
    
    print(f"开始创建进度条，数据加载器长度: {len(train_loader)}")
    progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1} Training', disable=True)  # 禁用tqdm显示
    print(f"进度条创建完成，开始遍历数据...")
    
    for batch_idx, (img1, img2, targets) in enumerate(progress_bar):
        if batch_idx % 100 == 0:
            print(f"处理第 {batch_idx} 个batch")
        img1, img2, targets = img1.to(device), img2.to(device), targets.to(device)
        
        optimizer.zero_grad()
        
        # 前向传播
        outputs = model(img1, img2)
        
        # 计算损失
        loss, contrastive_loss, focal_loss = criterion(outputs, targets)
        
        # 反向传播
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # 统计
        total_loss += loss.item()
        total_contrastive_loss += contrastive_loss.item()
        total_focal_loss += focal_loss.item()
        
        all_predictions.extend(outputs.detach().cpu().numpy())
        all_targets.extend(targets.detach().cpu().numpy())
        
        # 更新进度条
        progress_bar.set_postfix({
            'Loss': f'{loss.item():.4f}',
            'Cont': f'{contrastive_loss.item():.4f}',
            'Focal': f'{focal_loss.item():.4f}'
        })
    
    # 计算平均损失和指标
    avg_loss = total_loss / len(train_loader)
    avg_contrastive = total_contrastive_loss / len(train_loader)
    avg_focal = total_focal_loss / len(train_loader)
    
    metrics = calculate_metrics(np.array(all_predictions), np.array(all_targets))
    
    return {
        'loss': avg_loss,
        'contrastive_loss': avg_contrastive,
        'focal_loss': avg_focal,
        **metrics
    }

def validate_epoch(model, val_loader, criterion, device, epoch):
    """验证一个epoch"""
    print(f"validate_epoch函数开始执行，epoch={epoch+1}")
    model.eval()
    total_loss = 0
    total_contrastive_loss = 0
    total_focal_loss = 0
    all_predictions = []
    all_targets = []
    
    progress_bar = tqdm(val_loader, desc=f'Epoch {epoch+1} Validation', disable=True)  # 禁用tqdm显示
    
    with torch.no_grad():
        for batch_idx, (img1, img2, targets) in enumerate(progress_bar):
            img1, img2, targets = img1.to(device), img2.to(device), targets.to(device)
            
            # 前向传播
            outputs = model(img1, img2)
            
            # 计算损失
            loss, contrastive_loss, focal_loss = criterion(outputs, targets)
            
            # 统计
            total_loss += loss.item()
            total_contrastive_loss += contrastive_loss.item()
            total_focal_loss += focal_loss.item()
            
            all_predictions.extend(outputs.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            
            # 更新进度条
            progress_bar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Cont': f'{contrastive_loss.item():.4f}',
                'Focal': f'{focal_loss.item():.4f}'
            })
    
    # 计算平均损失和指标
    avg_loss = total_loss / len(val_loader)
    avg_contrastive = total_contrastive_loss / len(val_loader)
    avg_focal = total_focal_loss / len(val_loader)
    
    metrics = calculate_metrics(np.array(all_predictions), np.array(all_targets))
    
    return {
        'loss': avg_loss,
        'contrastive_loss': avg_contrastive,
        'focal_loss': avg_focal,
        **metrics
    }

def train_fold(fold_idx, train_json, val_json, data_dir, num_epochs=50, device='cuda'):
    """训练单个折叠"""
    print(f"\n=== 开始训练 Fold {fold_idx+1} ===")
    
    # 获取数据变换
    train_transform, val_transform = get_transforms()
    
    # 加载数据
    train_pairs = load_data_from_json(train_json, data_dir)
    val_pairs = load_data_from_json(val_json, data_dir)
    
    # 平衡训练数据
    train_pairs = balance_dataset(train_pairs, max_samples_per_class=5000)
    
    # 创建数据集和数据加载器
    train_dataset = SiameseSealDataset(data_dir, samples=train_pairs, transform=train_transform)
    val_dataset = SiameseSealDataset(data_dir, samples=val_pairs, transform=val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0, pin_memory=True)
    
    print(f"训练样本数: {len(train_dataset)}, 验证样本数: {len(val_dataset)}")
    
    # 创建模型
    print("正在创建孪生网络模型...")
    model = create_siamese_model(num_classes=2, pretrained=True)
    print(f"模型创建成功，参数数量: {sum(p.numel() for p in model.parameters())}")
    
    print("正在将模型移动到设备...")
    model = model.to(device)
    print("模型已移动到设备")
    
    # 创建损失函数和优化器
    print("正在创建损失函数...")
    criterion = CombinedLoss(contrastive_weight=0.3, focal_weight=0.7, margin=1.0)
    print("正在创建优化器...")
    optimizer = create_optimizer(model, learning_rate=1e-3, weight_decay=1e-4)
    print("损失函数和优化器创建完成")
    
    # 学习率调度器
    print("正在创建学习率调度器...")
    scheduler = WarmupCosineScheduler(optimizer, warmup_epochs=5, total_epochs=num_epochs, 
                                    base_lr=1e-3, min_lr=1e-6)
    print("学习率调度器创建完成")
    
    # 早停机制
    print("正在创建早停机制...")
    early_stopping = EarlyStopping(patience=15, min_delta=0.001)
    print("早停机制创建完成")
    
    # 训练历史
    print("正在初始化训练历史和变量...")
    history = defaultdict(list)
    best_f1 = 0
    best_model_path = os.path.join(DATA_CONFIG['output_dir'], f'best_siamese_model_fold_{fold_idx+1}.pth')
    print("初始化完成，开始训练循环...")
    
    # 训练循环
    for epoch in range(num_epochs):
        print(f"开始第 {epoch+1} 轮训练...")
        # 更新学习率
        current_lr = scheduler.step()
        print(f"学习率更新完成: {current_lr:.6f}")
        
        # 训练
        print(f"开始调用 train_epoch 函数...")
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device, epoch)
        print(f"train_epoch 函数调用完成")
        
        # 验证
        val_metrics = validate_epoch(model, val_loader, criterion, device, epoch)
        
        # 记录历史
        for key, value in train_metrics.items():
            history[f'train_{key}'].append(value)
        for key, value in val_metrics.items():
            history[f'val_{key}'].append(value)
        history['lr'].append(current_lr)
        
        # 打印结果
        print(f"Epoch {epoch+1}/{num_epochs}:")
        print(f"  Train - Loss: {train_metrics['loss']:.4f}, F1: {train_metrics['f1_score']:.4f}")
        print(f"  Val   - Loss: {val_metrics['loss']:.4f}, F1: {val_metrics['f1_score']:.4f}")
        print(f"  LR: {current_lr:.6f}")
        
        # 保存最佳模型
        if val_metrics['f1_score'] > best_f1:
            best_f1 = val_metrics['f1_score']
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch,
                'f1_score': best_f1,
                'history': dict(history)
            }, best_model_path)
            print(f"  保存最佳模型 (F1: {best_f1:.4f})")
        
        # 早停检查
        if early_stopping(val_metrics['f1_score'], model):
            print(f"早停触发，在第 {epoch+1} 轮停止训练")
            break
    
    print(f"Fold {fold_idx+1} 训练完成，最佳 F1-score: {best_f1:.4f}")
    return best_f1, history

def cross_validation_training(data_dir, k_folds=6, num_epochs=50):
    """交叉验证训练"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    fold_f1_scores = []
    
    for fold in range(k_folds):
        train_json = os.path.join(data_dir, f'train_{fold+1}.json')
        val_json = os.path.join(data_dir, f'val_{fold+1}.json')
        
        if not os.path.exists(train_json) or not os.path.exists(val_json):
            print(f"跳过 Fold {fold+1}: 数据文件不存在")
            continue
        
        fold_f1, history = train_fold(fold, train_json, val_json, data_dir, num_epochs, device)
        fold_f1_scores.append(fold_f1)
    
    # 计算平均F1分数
    if fold_f1_scores:
        avg_f1 = np.mean(fold_f1_scores)
        std_f1 = np.std(fold_f1_scores)
        print(f"\n=== 交叉验证结果 ===")
        print(f"各折叠 F1-score: {fold_f1_scores}")
        print(f"平均 F1-score: {avg_f1:.4f} ± {std_f1:.4f}")
        
        # 保存结果
        results = {
            'fold_f1_scores': fold_f1_scores,
            'mean_f1': avg_f1,
            'std_f1': std_f1
        }
        
        with open(os.path.join(DATA_CONFIG['output_dir'], 'cv_results.json'), 'w') as f:
            json.dump(results, f, indent=2)
        
        return avg_f1
    else:
        print("没有成功训练任何折叠")
        return 0

def final_training(data_dir, num_epochs=50):
    """使用所有数据进行最终训练"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n=== 开始最终训练 ===")
    print(f"使用设备: {device}")
    
    # 使用所有训练数据
    train_json = os.path.join(data_dir, 'train_all.json')
    
    if not os.path.exists(train_json):
        print(f"最终训练数据文件不存在: {train_json}")
        return
    
    # 获取数据变换
    train_transform, _ = get_transforms()
    
    # 加载数据
    train_pairs = load_data_from_json(train_json, data_dir)
    train_pairs = balance_dataset(train_pairs, max_samples_per_class=8000)
    
    # 创建数据集和数据加载器
    train_dataset = SiameseSealDataset(data_dir, samples=train_pairs, transform=train_transform)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0, pin_memory=True)
    
    print(f"最终训练样本数: {len(train_dataset)}")
    
    # 创建模型
    model = create_siamese_model(num_classes=2, pretrained=True)
    model = model.to(device)
    
    # 创建损失函数和优化器
    criterion = CombinedLoss(contrastive_weight=0.3, focal_weight=0.7, margin=1.0)
    optimizer = create_optimizer(model, learning_rate=8e-4, weight_decay=1e-4)
    
    # 学习率调度器
    scheduler = WarmupCosineScheduler(optimizer, warmup_epochs=5, total_epochs=num_epochs, 
                                    base_lr=8e-4, min_lr=1e-6)
    
    # 训练历史
    history = defaultdict(list)
    best_model_path = os.path.join(DATA_CONFIG['output_dir'], 'final_siamese_model.pth')
    
    # 训练循环
    for epoch in range(num_epochs):
        # 更新学习率
        current_lr = scheduler.step()
        
        # 训练
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device, epoch)
        
        # 记录历史
        for key, value in train_metrics.items():
            history[f'train_{key}'].append(value)
        history['lr'].append(current_lr)
        
        # 打印结果
        print(f"Epoch {epoch+1}/{num_epochs}:")
        print(f"  Train - Loss: {train_metrics['loss']:.4f}, F1: {train_metrics['f1_score']:.4f}")
        print(f"  LR: {current_lr:.6f}")
        
        # 定期保存模型
        if (epoch + 1) % 10 == 0 or epoch == num_epochs - 1:
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch,
                'history': dict(history)
            }, best_model_path)
            print(f"  保存模型检查点")
    
    print("最终训练完成")
    return model

def main():
    parser = argparse.ArgumentParser(description='孪生网络印章鉴伪训练')
    parser.add_argument('--mode', type=str, choices=['cv', 'final', 'both'], default='both',
                       help='训练模式: cv(交叉验证), final(最终训练), both(两者都做)')
    parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--data_dir', type=str, default=DATA_CONFIG['train_data_dir'], help='数据目录')
    
    args = parser.parse_args()
    
    # 设置随机种子
    set_seed(42)
    
    # 创建输出目录
    os.makedirs(DATA_CONFIG['output_dir'], exist_ok=True)
    
    if args.mode in ['cv', 'both']:
        print("开始交叉验证训练...")
        avg_f1 = cross_validation_training(args.data_dir, k_folds=6, num_epochs=args.epochs)
        print(f"交叉验证平均 F1-score: {avg_f1:.4f}")
    
    if args.mode in ['final', 'both']:
        print("开始最终训练...")
        final_model = final_training(args.data_dir, num_epochs=args.epochs)
    
    print("训练完成！")

if __name__ == '__main__':
    main()