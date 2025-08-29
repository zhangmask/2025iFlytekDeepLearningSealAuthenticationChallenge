# -*- coding: utf-8 -*-
"""
印章鉴伪模型评估工具
计算F1-score、准确率、精确率、召回率等指标
"""

import os
import json
import argparse
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns

from config import DATA_CONFIG


def load_predictions(pred_file: str) -> Tuple[List[int], List[float], List[Tuple[str, str]]]:
    """
    加载预测结果
    
    Args:
        pred_file: 预测结果文件路径
    
    Returns:
        (预测标签, 预测概率, 图像对路径)
    """
    with open(pred_file, 'r', encoding='utf-8') as f:
        content = f.read().strip()
    
    # 尝试解析为JSON格式
    try:
        data = json.loads(content)
        predictions = [item['prediction'] for item in data]
        probabilities = [item['probability'] for item in data]
        pairs = [(item['img1'], item['img2']) for item in data]
        return predictions, probabilities, pairs
    except json.JSONDecodeError:
        # 如果不是JSON格式，尝试解析为纯文本格式（每行一个预测标签）
        lines = content.split('\n')
        predictions = [int(line.strip()) for line in lines if line.strip()]
        # 对于纯文本格式，我们没有概率和图像对信息
        probabilities = [0.5] * len(predictions)  # 默认概率
        pairs = [(f"img_{i}_1", f"img_{i}_2") for i in range(len(predictions))]  # 默认图像对
        return predictions, probabilities, pairs


def load_ground_truth(gt_file: str) -> Tuple[List[int], List[Tuple[str, str]]]:
    """
    加载真实标签
    
    Args:
        gt_file: 真实标签文件路径
    
    Returns:
        (真实标签, 图像对路径)
    """
    with open(gt_file, 'r', encoding='utf-8') as f:
        content = f.read().strip()
    
    # 尝试解析为JSON格式
    try:
        data = json.loads(content)
        labels = []
        pairs = []
        
        if isinstance(data, dict):
            # 处理训练数据格式
            for key, pair_list in data.items():
                for pair in pair_list:
                    if len(pair) == 2:
                        pairs.append((pair[0], pair[1]))
                        # 根据文件名判断是否为同一印章
                        # 假设同一印章的文件名前缀相同（如 "3_1" 和 "3_2" 为同一印章）
                        prefix1 = pair[0].split('/')[0] if '/' in pair[0] else pair[0].split('_')[0]
                        prefix2 = pair[1].split('/')[0] if '/' in pair[1] else pair[1].split('_')[0]
                        
                        # 同一印章为负样本(0)，不同印章为正样本(1)
                        label = 0 if prefix1 == prefix2 else 1
                        labels.append(label)
        elif isinstance(data, list):
            # 处理其他格式
            for item in data:
                if isinstance(item, dict) and 'label' in item:
                    labels.append(item['label'])
                    pairs.append((item['img1'], item['img2']))
                elif isinstance(item, list) and len(item) == 3:
                    # [img1, img2, label] 格式
                    pairs.append((item[0], item[1]))
                    labels.append(item[2])
        
        return labels, pairs
    except json.JSONDecodeError:
        # 如果不是JSON格式，尝试解析为纯文本格式（每行一个标签）
        lines = content.split('\n')
        labels = [int(line.strip()) for line in lines if line.strip()]
        # 对于纯文本格式，我们没有图像对信息
        pairs = [(f"img_{i}_1", f"img_{i}_2") for i in range(len(labels))]  # 默认图像对
        return labels, pairs


def align_predictions_and_labels(pred_pairs: List[Tuple[str, str]], pred_labels: List[int], pred_probs: List[float],
                                gt_pairs: List[Tuple[str, str]], gt_labels: List[int]) -> Tuple[List[int], List[int], List[float]]:
    """
    对齐预测结果和真实标签
    
    Args:
        pred_pairs: 预测的图像对
        pred_labels: 预测标签
        pred_probs: 预测概率
        gt_pairs: 真实的图像对
        gt_labels: 真实标签
    
    Returns:
        (对齐后的预测标签, 对齐后的真实标签, 对齐后的预测概率)
    """
    # 创建真实标签的映射
    gt_dict = {pair: label for pair, label in zip(gt_pairs, gt_labels)}
    
    aligned_pred = []
    aligned_gt = []
    aligned_probs = []
    
    for i, pair in enumerate(pred_pairs):
        if pair in gt_dict:
            aligned_pred.append(pred_labels[i])
            aligned_gt.append(gt_dict[pair])
            aligned_probs.append(pred_probs[i])
        else:
            # 尝试反向匹配
            reverse_pair = (pair[1], pair[0])
            if reverse_pair in gt_dict:
                aligned_pred.append(pred_labels[i])
                aligned_gt.append(gt_dict[reverse_pair])
                aligned_probs.append(pred_probs[i])
    
    print(f"Aligned {len(aligned_pred)} samples out of {len(pred_pairs)} predictions")
    return aligned_pred, aligned_gt, aligned_probs


def calculate_metrics(y_true: List[int], y_pred: List[int], y_prob: Optional[List[float]] = None) -> Dict[str, float]:
    """
    计算评估指标
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        y_prob: 预测概率（可选）
    
    Returns:
        指标字典
    """
    metrics = {}
    
    # 基本分类指标
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['precision'] = precision_score(y_true, y_pred, average='binary', zero_division=0)
    metrics['recall'] = recall_score(y_true, y_pred, average='binary', zero_division=0)
    metrics['f1_score'] = f1_score(y_true, y_pred, average='binary', zero_division=0)
    
    # 宏平均和微平均
    metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['f1_score_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    
    # 混淆矩阵元素
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics['true_positive'] = int(tp)
    metrics['false_positive'] = int(fp)
    metrics['true_negative'] = int(tn)
    metrics['false_negative'] = int(fn)
    
    # 特异性
    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    # AUC（如果提供概率）
    if y_prob is not None:
        try:
            metrics['auc'] = roc_auc_score(y_true, y_prob)
        except ValueError:
            metrics['auc'] = 0.0
    
    return metrics


def plot_confusion_matrix(y_true: List[int], y_pred: List[int], output_path: str):
    """
    绘制混淆矩阵
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        output_path: 输出路径
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Confusion matrix saved to {output_path}")


def plot_roc_curve(y_true: List[int], y_prob: List[float], output_path: str):
    """
    绘制ROC曲线
    
    Args:
        y_true: 真实标签
        y_prob: 预测概率
        output_path: 输出路径
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"ROC curve saved to {output_path}")


def analyze_errors(y_true: List[int], y_pred: List[int], y_prob: List[float], 
                  pairs: List[Tuple[str, str]], output_path: str):
    """
    分析错误预测
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        y_prob: 预测概率
        pairs: 图像对路径
        output_path: 输出路径
    """
    errors = []
    
    for i, (true_label, pred_label, prob, pair) in enumerate(zip(y_true, y_pred, y_prob, pairs)):
        if true_label != pred_label:
            error_type = "False Positive" if pred_label == 1 else "False Negative"
            confidence = max(prob, 1 - prob)
            
            errors.append({
                'index': i,
                'img1': pair[0],
                'img2': pair[1],
                'true_label': true_label,
                'pred_label': pred_label,
                'probability': prob,
                'confidence': confidence,
                'error_type': error_type
            })
    
    # 按置信度排序
    errors.sort(key=lambda x: x['confidence'], reverse=True)
    
    # 保存错误分析
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(errors, f, ensure_ascii=False, indent=2)
    
    print(f"Error analysis saved to {output_path}")
    print(f"Total errors: {len(errors)}")
    
    if errors:
        fp_count = sum(1 for e in errors if e['error_type'] == 'False Positive')
        fn_count = sum(1 for e in errors if e['error_type'] == 'False Negative')
        avg_confidence = np.mean([e['confidence'] for e in errors])
        
        print(f"False Positives: {fp_count}")
        print(f"False Negatives: {fn_count}")
        print(f"Average error confidence: {avg_confidence:.4f}")


def generate_report(metrics: Dict[str, float], output_path: str):
    """
    生成评估报告
    
    Args:
        metrics: 指标字典
        output_path: 输出路径
    """
    report = {
        'evaluation_summary': {
            'accuracy': metrics['accuracy'],
            'precision': metrics['precision'],
            'recall': metrics['recall'],
            'f1_score': metrics['f1_score'],
            'specificity': metrics['specificity']
        },
        'detailed_metrics': metrics,
        'confusion_matrix': {
            'true_positive': metrics['true_positive'],
            'false_positive': metrics['false_positive'],
            'true_negative': metrics['true_negative'],
            'false_negative': metrics['false_negative']
        }
    }
    
    # 保存JSON报告
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    # 打印报告
    print("\n=== Evaluation Report ===")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1_score']:.4f}")
    print(f"Specificity: {metrics['specificity']:.4f}")
    
    if 'auc' in metrics:
        print(f"AUC:       {metrics['auc']:.4f}")
    
    print("\n=== Confusion Matrix ===")
    print(f"True Positive:  {metrics['true_positive']}")
    print(f"False Positive: {metrics['false_positive']}")
    print(f"True Negative:  {metrics['true_negative']}")
    print(f"False Negative: {metrics['false_negative']}")
    
    print(f"\nDetailed report saved to {output_path}")


def evaluate_predictions(pred_file: str, gt_file: str, output_dir: str):
    """
    评估预测结果
    
    Args:
        pred_file: 预测结果文件
        gt_file: 真实标签文件
        output_dir: 输出目录
    """
    print("Loading predictions and ground truth...")
    
    # 加载预测结果
    pred_labels, pred_probs, pred_pairs = load_predictions(pred_file)
    print(f"Loaded {len(pred_labels)} predictions")
    
    # 加载真实标签
    gt_labels, gt_pairs = load_ground_truth(gt_file)
    print(f"Loaded {len(gt_labels)} ground truth labels")
    
    # 对齐预测和真实标签
    aligned_pred, aligned_gt, aligned_probs = align_predictions_and_labels(
        pred_pairs, pred_labels, pred_probs, gt_pairs, gt_labels
    )
    
    if not aligned_pred:
        print("Error: No aligned samples found")
        return
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 计算指标
    print("\nCalculating metrics...")
    metrics = calculate_metrics(aligned_gt, aligned_pred, aligned_probs)
    
    # 生成报告
    report_path = os.path.join(output_dir, 'evaluation_report.json')
    generate_report(metrics, report_path)
    
    # 绘制混淆矩阵
    cm_path = os.path.join(output_dir, 'confusion_matrix.png')
    plot_confusion_matrix(aligned_gt, aligned_pred, cm_path)
    
    # 绘制ROC曲线
    if aligned_probs and len(set(aligned_gt)) > 1:
        roc_path = os.path.join(output_dir, 'roc_curve.png')
        plot_roc_curve(aligned_gt, aligned_probs, roc_path)
    
    # 错误分析
    error_path = os.path.join(output_dir, 'error_analysis.json')
    analyze_errors(aligned_gt, aligned_pred, aligned_probs, 
                  [pred_pairs[i] for i in range(len(pred_pairs)) if pred_pairs[i] in gt_pairs or (pred_pairs[i][1], pred_pairs[i][0]) in gt_pairs],
                  error_path)
    
    print(f"\nEvaluation completed. Results saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate Seal Authentication Model')
    parser.add_argument('--pred_file', type=str, required=True,
                       help='Path to the prediction file')
    parser.add_argument('--gt_file', type=str, required=True,
                       help='Path to the ground truth file')
    parser.add_argument('--output_dir', type=str, default=os.path.join(DATA_CONFIG['output_dir'], 'evaluation'),
                       help='Output directory for evaluation results')
    
    args = parser.parse_args()
    
    print("=== Seal Authentication Model Evaluation ===")
    print(f"Prediction file: {args.pred_file}")
    print(f"Ground truth file: {args.gt_file}")
    print(f"Output directory: {args.output_dir}")
    
    # 执行评估
    evaluate_predictions(args.pred_file, args.gt_file, args.output_dir)


if __name__ == '__main__':
    main()