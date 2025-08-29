# -*- coding: utf-8 -*-
"""
印章鉴伪模型推理脚本
用于加载训练好的模型并对测试数据进行预测
"""

import os
import sys
import json
import argparse
from typing import List, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
from PIL import Image
import cv2
from tqdm import tqdm

# 添加submit目录到路径，以便导入模型
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'submit', 'submit'))
from model import model_class

from config import MODEL_CONFIG, DATA_CONFIG, INFERENCE_CONFIG
from data_loader import get_transforms
from train import SealAuthenticationModel


class TestDataset(Dataset):
    """
    测试数据集类
    """
    
    def __init__(self, test_pairs: List[Tuple[str, str]], data_dir: str, transform=None):
        """
        Args:
            test_pairs: 测试图像对列表 [(img1_path, img2_path), ...]
            data_dir: 数据目录路径
            transform: 图像变换
        """
        self.test_pairs = test_pairs
        self.data_dir = data_dir
        self.transform = transform
    
    def __len__(self):
        return len(self.test_pairs)
    
    def __getitem__(self, idx):
        img1_path, img2_path = self.test_pairs[idx]
        
        # 加载图像
        img1_full_path = os.path.join(self.data_dir, img1_path)
        img2_full_path = os.path.join(self.data_dir, img2_path)
        
        try:
            img1 = Image.open(img1_full_path).convert('RGB')
            img2 = Image.open(img2_full_path).convert('RGB')
        except Exception as e:
            print(f"Error loading images {img1_path}, {img2_path}: {e}")
            # 返回空白图像作为fallback
            img1 = Image.new('RGB', (224, 224), (0, 0, 0))
            img2 = Image.new('RGB', (224, 224), (0, 0, 0))
        
        # 确保图像尺寸一致
        input_size = MODEL_CONFIG['input_size']
        if isinstance(input_size, (list, tuple)):
            target_size = tuple(input_size)
        else:
            target_size = (input_size, input_size)
        
        img1 = img1.resize(target_size)
        img2 = img2.resize(target_size)
        
        # 水平拼接图像
        combined_img = Image.new('RGB', (target_size[0] * 2, target_size[1]))
        combined_img.paste(img1, (0, 0))
        combined_img.paste(img2, (target_size[0], 0))
        
        # 应用变换
        if self.transform:
            combined_img = self.transform(combined_img)
        
        return combined_img, (img1_path, img2_path)


def load_test_data(test_file_path: str) -> List[Tuple[str, str]]:
    """
    加载测试数据
    
    Args:
        test_file_path: 测试数据文件路径
    
    Returns:
        测试图像对列表
    """
    if not os.path.exists(test_file_path):
        print(f"Warning: Test file {test_file_path} not found")
        return []
    
    with open(test_file_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    
    test_pairs = []
    
    # 根据数据格式解析测试对
    if isinstance(test_data, dict):
        # 如果是字典格式，类似训练数据
        for key, pairs in test_data.items():
            for pair in pairs:
                if len(pair) == 2:
                    test_pairs.append((pair[0], pair[1]))
    elif isinstance(test_data, list):
        # 如果是列表格式
        for item in test_data:
            if isinstance(item, list) and len(item) == 2:
                test_pairs.append((item[0], item[1]))
            elif isinstance(item, dict) and 'img1' in item and 'img2' in item:
                test_pairs.append((item['img1'], item['img2']))
    
    print(f"Loaded {len(test_pairs)} test pairs from {test_file_path}")
    return test_pairs


def load_model(model_path: str, device: str) -> nn.Module:
    """
    加载训练好的模型
    
    Args:
        model_path: 模型文件路径
        device: 设备
    
    Returns:
        加载的模型
    """
    # 创建模型实例
    model = SealAuthenticationModel(num_classes=MODEL_CONFIG['num_classes'])
    
    # 加载模型权重
    if os.path.exists(model_path):
        print(f"Loading model from {model_path}")
        checkpoint = torch.load(model_path, map_location=device)
        
        # 处理不同的保存格式
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
    else:
        print(f"Warning: Model file {model_path} not found, using random weights")
    
    model = model.to(device)
    model.eval()
    
    return model


def predict_batch(model: nn.Module, dataloader: DataLoader, device: str) -> Tuple[List[float], List[int], List[Tuple[str, str]]]:
    """
    批量预测
    
    Args:
        model: 模型
        dataloader: 数据加载器
        device: 设备
    
    Returns:
        (概率列表, 预测标签列表, 图像对路径列表)
    """
    model.eval()
    
    all_probs = []
    all_predictions = []
    all_pairs = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Predicting')
        for batch_idx, (images, pairs) in enumerate(pbar):
            images = images.to(device)
            
            # 前向传播
            outputs = model(images)
            
            # 处理知识蒸馏输出
            if isinstance(outputs, tuple):
                logits = outputs[0]  # 使用主输出
            else:
                logits = outputs
            
            # 计算概率和预测
            probs = F.softmax(logits, dim=1)
            predictions = torch.argmax(logits, dim=1)
            
            # 收集结果
            all_probs.extend(probs[:, 1].cpu().numpy().tolist())  # 正样本概率
            all_predictions.extend(predictions.cpu().numpy().tolist())
            
            # 处理pairs - pairs是一个包含两个元组的元组 (img1_paths, img2_paths)
            img1_paths, img2_paths = pairs
            for img1, img2 in zip(img1_paths, img2_paths):
                all_pairs.append((img1, img2))
            
            # 更新进度条
            pbar.set_postfix({'batch': f'{batch_idx + 1}/{len(dataloader)}'})
    
    return all_probs, all_predictions, all_pairs


def save_predictions(predictions: List[int], probs: List[float], pairs: List[Tuple[str, str]], output_path: str):
    """
    保存预测结果
    
    Args:
        predictions: 预测标签列表
        probs: 预测概率列表
        pairs: 图像对路径列表
        output_path: 输出文件路径
    """
    results = []
    
    for i, (pred, prob, pair) in enumerate(zip(predictions, probs, pairs)):
        img1, img2 = pair
        result = {
            'id': i,
            'img1': img1,
            'img2': img2,
            'prediction': int(pred),
            'probability': float(prob),
            'confidence': float(max(prob, 1 - prob))  # 置信度
        }
        results.append(result)
    
    # 保存为JSON格式
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"Predictions saved to {output_path}")
    
    # 打印统计信息
    positive_count = sum(predictions)
    total_count = len(predictions)
    avg_confidence = np.mean([result['confidence'] for result in results])
    
    print(f"\n=== Prediction Statistics ===")
    print(f"Total samples: {total_count}")
    print(f"Positive predictions: {positive_count} ({positive_count/total_count*100:.1f}%)")
    print(f"Negative predictions: {total_count - positive_count} ({(total_count - positive_count)/total_count*100:.1f}%)")
    print(f"Average confidence: {avg_confidence:.4f}")


def create_submission_file(predictions: List[int], output_path: str):
    """
    创建比赛提交文件
    
    Args:
        predictions: 预测标签列表
        output_path: 输出文件路径
    """
    # 简单的提交格式：每行一个预测结果
    with open(output_path, 'w') as f:
        for pred in predictions:
            f.write(f"{pred}\n")
    
    print(f"Submission file saved to {output_path}")


def inference_on_test_data(model_path: str, test_file: str, output_dir: str, batch_size: int = None):
    """
    对测试数据进行推理
    
    Args:
        model_path: 模型文件路径
        test_file: 测试数据文件路径
        output_dir: 输出目录
        batch_size: 批量大小
    """
    # 设置设备
    device = torch.device(INFERENCE_CONFIG['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 设置批量大小
    if batch_size is None:
        batch_size = INFERENCE_CONFIG['batch_size']
    
    # 加载测试数据
    test_pairs = load_test_data(test_file)
    if not test_pairs:
        print("No test data found")
        return
    
    # 创建数据集和数据加载器
    transform = get_transforms(is_training=False)  # 使用验证时的变换
    test_dataset = TestDataset(test_pairs, DATA_CONFIG['train_data_dir'], transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    print(f"Test dataset size: {len(test_dataset)}")
    print(f"Test batches: {len(test_loader)}")
    
    # 加载模型
    model = load_model(model_path, device)
    
    # 进行预测
    print("\nStarting inference...")
    probs, predictions, pairs = predict_batch(model, test_loader, device)
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存详细预测结果
    detailed_output_path = os.path.join(output_dir, 'detailed_predictions.json')
    save_predictions(predictions, probs, pairs, detailed_output_path)
    
    # 创建提交文件
    submission_output_path = os.path.join(output_dir, 'submission.txt')
    create_submission_file(predictions, submission_output_path)
    
    print(f"\nInference completed. Results saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Inference for Seal Authentication Model')
    parser.add_argument('--model_path', type=str, default=DATA_CONFIG['model_path'],
                       help='Path to the trained model')
    parser.add_argument('--test_file', type=str, required=True,
                       help='Path to the test data file')
    parser.add_argument('--output_dir', type=str, default=os.path.join(DATA_CONFIG['output_dir'], 'inference'),
                       help='Output directory for predictions')
    parser.add_argument('--batch_size', type=int, default=INFERENCE_CONFIG['batch_size'],
                       help='Batch size for inference')
    
    args = parser.parse_args()
    
    print("=== Seal Authentication Model Inference ===")
    print(f"Model path: {args.model_path}")
    print(f"Test file: {args.test_file}")
    print(f"Output directory: {args.output_dir}")
    print(f"Batch size: {args.batch_size}")
    
    # 执行推理
    inference_on_test_data(
        model_path=args.model_path,
        test_file=args.test_file,
        output_dir=args.output_dir,
        batch_size=args.batch_size
    )


if __name__ == '__main__':
    main()