# -*- coding: utf-8 -*-
"""
印章鉴伪数据加载和预处理模块
支持JSON格式的样本对数据加载、图像预处理和数据增强
"""

import os
import json
import random

def balance_dataset(pairs, max_samples_per_class=None):
    """平衡正负样本数量"""
    positive_pairs = [p for p in pairs if p[2] == 1]
    negative_pairs = [p for p in pairs if p[2] == 0]
    
    print(f"原始数据: 正样本 {len(positive_pairs)}, 负样本 {len(negative_pairs)}")
    
    # 如果指定了最大样本数，则限制每类样本数量
    if max_samples_per_class:
        positive_pairs = positive_pairs[:max_samples_per_class]
        negative_pairs = negative_pairs[:max_samples_per_class]
    else:
        # 平衡到较小的类别数量
        min_count = min(len(positive_pairs), len(negative_pairs))
        positive_pairs = positive_pairs[:min_count]
        negative_pairs = negative_pairs[:min_count]
    
    balanced_pairs = positive_pairs + negative_pairs
    random.shuffle(balanced_pairs)
    
    print(f"平衡后数据: 正样本 {len(positive_pairs)}, 负样本 {len(negative_pairs)}")
    return balanced_pairs
from typing import List, Tuple, Dict, Any

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import numpy as np

from config import DATA_CONFIG, TRAIN_CONFIG, MODEL_CONFIG


class SiameseSealDataset(Dataset):
    """
    印章图像对数据集
    负样本：同一印章的不同图像（标签0）
    正样本：不同印章的图像对（标签1）
    """
    
    def __init__(self, data_dir: str, json_files=None, samples=None, transform=None, is_training=True):
        """
        初始化数据集
        
        Args:
            data_dir: 数据根目录
            json_files: JSON标注文件列表（可选）
            samples: 预处理的样本列表（可选）
            transform: 图像变换
            is_training: 是否为训练模式
        """
        self.data_dir = data_dir
        self.transform = transform
        self.is_training = is_training
        
        # 加载所有样本对
        if samples is not None:
            self.samples = samples
        elif json_files is not None:
            self.samples = self._load_samples(json_files)
        else:
            raise ValueError("Either json_files or samples must be provided")
        
        print(f"Loaded {len(self.samples)} image pairs")
    
    def _load_samples(self, json_files: List[str]) -> List[Tuple[str, str, int]]:
        """
        正确解析JSON格式：第一个列表是负样本对，第二个列表是正样本对
        
        Args:
            json_files: JSON文件路径列表
            
        Returns:
            samples: [(image1_path, image2_path, label), ...]
        """
        samples = []
        
        for json_file in json_files:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            for seal_id, pair_lists in data.items():
                # 每个印章ID下有两个列表
                if len(pair_lists) >= 2:
                    # 第一个列表：负样本对（不同印章）
                    negative_pairs = pair_lists[0]
                    for pair in negative_pairs:
                        img1_path, img2_path = pair
                        samples.append((img1_path, img2_path, 0))  # 负样本，标签为0
                    
                    # 第二个列表：正样本对（同一印章）
                    positive_pairs = pair_lists[1]
                    for pair in positive_pairs:
                        img1_path, img2_path = pair
                        samples.append((img1_path, img2_path, 1))  # 正样本，标签为1
        
        return samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        获取一个样本
        
        Returns:
            img1: 第一张图像张量
            img2: 第二张图像张量
            label: 标签张量
        """
        img1_path, img2_path, label = self.samples[idx]
        
        # 加载图像
        img1 = self._load_image(img1_path)
        img2 = self._load_image(img2_path)
        
        # 应用变换
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
        
        return img1, img2, torch.tensor(label, dtype=torch.float32)
    
    def _load_image(self, img_path: str) -> Image.Image:
        """
        加载图像
        
        Args:
            img_path: 图像相对路径
            
        Returns:
            image: PIL图像
        """
        full_path = os.path.join(self.data_dir, img_path)
        
        if not os.path.exists(full_path):
            raise FileNotFoundError(f"Image not found: {full_path}")
        
        image = Image.open(full_path).convert('RGB')
        return image


def load_data_from_json(json_file: str, data_dir: str) -> List[Tuple[str, str, int]]:
    """
    从JSON文件加载数据对
    
    Args:
        json_file: JSON文件路径
        data_dir: 数据目录路径
        
    Returns:
        samples: [(img1_path, img2_path, label), ...] 列表
    """
    samples = []
    
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
        for seal_id, pair_lists in data.items():
            # 每个印章ID下有两个列表
            if len(pair_lists) >= 2:
                # 第一个列表：负样本对（不同印章）
                negative_pairs = pair_lists[0]
                for pair in negative_pairs:
                    img1_path, img2_path = pair
                    samples.append((img1_path, img2_path, 0))  # 负样本，标签为0
                
                # 第二个列表：正样本对（同一印章）
                positive_pairs = pair_lists[1]
                for pair in positive_pairs:
                    img1_path, img2_path = pair
                    samples.append((img1_path, img2_path, 1))  # 正样本，标签为1
    
    return samples


def get_transforms(input_size=224):
    """获取孪生网络的数据变换，增强数据增强策略"""
    train_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.RandomRotation(20),  # 增加旋转角度
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),  # 添加仿射变换
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.15),  # 增强颜色抖动
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),  # 添加垂直翻转
        transforms.RandomGrayscale(p=0.1),  # 随机灰度化
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),  # 添加高斯模糊
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.1))  # 随机擦除
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform


def get_data_loaders(train_json_files: List[str], val_json_files: List[str]) -> Tuple[DataLoader, DataLoader]:
    """
    获取训练和验证数据加载器
    
    Args:
        train_json_files: 训练JSON文件列表
        val_json_files: 验证JSON文件列表
        
    Returns:
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
    """
    data_dir = DATA_CONFIG['train_data_dir']
    
    # 获取数据变换
    train_transform, val_transform = get_transforms()
    
    # 创建数据集
    train_dataset = SiameseSealDataset(
        data_dir=data_dir,
        json_files=train_json_files,
        transform=train_transform,
        is_training=True
    )
    
    val_dataset = SiameseSealDataset(
        data_dir=data_dir,
        json_files=val_json_files,
        transform=val_transform,
        is_training=False
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=TRAIN_CONFIG['batch_size'],
        shuffle=True,
        num_workers=TRAIN_CONFIG['num_workers'],
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=TRAIN_CONFIG['batch_size'],
        shuffle=False,
        num_workers=TRAIN_CONFIG['num_workers'],
        pin_memory=True
    )
    
    return train_loader, val_loader


def get_cross_validation_splits() -> List[Tuple[List[str], List[str]]]:
    """
    获取6折交叉验证的数据分割
    
    Returns:
        splits: [(train_files, val_files), ...] 列表
    """
    data_dir = DATA_CONFIG['train_data_dir']
    
    # 获取所有训练和验证JSON文件
    train_files = []
    val_files = []
    
    for i in range(1, 7):  # 1到6对印章
        train_file = os.path.join(data_dir, f'train_{i}.json')
        val_file = os.path.join(data_dir, f'val_{i}.json')
        
        if os.path.exists(train_file):
            train_files.append(train_file)
        if os.path.exists(val_file):
            val_files.append(val_file)
    
    # 6折交叉验证：每次选择1对作为验证集，其余5对作为训练集
    splits = []
    for i in range(6):
        # 验证集：第i对印章
        val_split = [train_files[i], val_files[i]] if i < len(val_files) else [train_files[i]]
        
        # 训练集：其余5对印章
        train_split = []
        for j in range(6):
            if j != i:
                train_split.append(train_files[j])
                if j < len(val_files):
                    train_split.append(val_files[j])
        
        splits.append((train_split, val_split))
    
    return splits


if __name__ == '__main__':
    # 测试数据加载
    splits = get_cross_validation_splits()
    print(f"Generated {len(splits)} cross-validation splits")
    
    for i, (train_files, val_files) in enumerate(splits):
        print(f"Fold {i+1}:")
        print(f"  Train files: {len(train_files)}")
        print(f"  Val files: {len(val_files)}")
        
        # 测试第一个fold的数据加载
        if i == 0:
            train_loader, val_loader = get_data_loaders(train_files, val_files)
            print(f"  Train batches: {len(train_loader)}")
            print(f"  Val batches: {len(val_loader)}")
            
            # 测试一个batch
            for batch_idx, (images, labels) in enumerate(train_loader):
                print(f"  Batch {batch_idx}: images shape {images.shape}, labels shape {labels.shape}")
                print(f"  Label distribution: {torch.bincount(labels)}")
                break
        
        print()