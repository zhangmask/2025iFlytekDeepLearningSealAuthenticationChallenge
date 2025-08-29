# -*- coding: utf-8 -*-
"""
印章鉴伪挑战赛配置文件
定义训练、推理和数据处理的相关参数
"""

import os

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 数据路径配置
DATA_CONFIG = {
    'train_data_dir': os.path.join(PROJECT_ROOT, 'train_data', 'train_data'),
    'submit_dir': os.path.join(PROJECT_ROOT, 'submit', 'submit'),
    'model_path': os.path.join(PROJECT_ROOT, 'submit', 'submit', 'model_weights.pth'),
    'output_dir': os.path.join(PROJECT_ROOT, 'outputs'),
}

# 模型配置
MODEL_CONFIG = {
    'num_classes': 2,  # 二分类：真伪印章
    'input_size': (192, 192),  # 减小输入图像尺寸以节省内存
    'channels': 3,  # RGB图像
}

# 训练配置
TRAIN_CONFIG = {
    'batch_size': 8,  # 进一步减小批次以节省GPU内存
    'num_epochs': 50,  # 减少训练轮数，使用早停
    'learning_rate': 1e-3,  # 适中的学习率
    'weight_decay': 1e-4,  # 减少权重衰减
    'num_workers': 4,
    'device': 'cuda',  # 'cuda' or 'cpu'
    'seed': 42,
    
    # 交叉验证配置
    'k_folds': 6,  # 6对印章，6折交叉验证
    
    # 优化器配置
    'optimizer': 'adamw',
    'scheduler': 'warmup_cosine',  # 使用预热余弦调度
    'warmup_epochs': 5,
    'momentum': 0.9,
    't_max': 50,
    'eta_min': 1e-6,
    
    # 早停参数
    'early_stopping_patience': 15,
    'early_stopping_min_delta': 0.001,
    
    # 损失函数参数
    'contrastive_weight': 0.3,
    'focal_weight': 0.7,
    'contrastive_margin': 1.0,
    'focal_alpha': 0.25,
    'focal_gamma': 2.0,
    
    # 数据增强配置
    'use_augmentation': True,
    'rotation_range': 30,  # 增加旋转角度
    'brightness_range': 0.3,  # 增强亮度变化
    'contrast_range': 0.3,  # 增强对比度变化
    'saturation_range': 0.3,  # 增强饱和度变化
    'hue_range': 0.15,  # 增强色调变化
    'horizontal_flip': 0.5,
    'vertical_flip': 0.3,  # 添加垂直翻转
    'affine_degrees': 15,  # 仿射变换角度
    'affine_translate': 0.1,  # 仿射变换平移
    'affine_scale': (0.9, 1.1),  # 仿射变换缩放
    'grayscale_prob': 0.1,  # 随机灰度化概率
    'gaussian_blur_prob': 0.2,  # 高斯模糊概率
    'gaussian_blur_kernel': (3, 7),  # 高斯模糊核大小
    'random_erasing_prob': 0.1,  # 随机擦除概率
    'normalize_mean': [0.485, 0.456, 0.406],
    'normalize_std': [0.229, 0.224, 0.225]
}

# 推理配置
INFERENCE_CONFIG = {
    'batch_size': 32,  # 孪生网络推理批次
    'device': 'cuda',
    'threshold': 0.5,  # 分类阈值
    'tta_enabled': True,  # 测试时增强
    'tta_transforms': 4,  # TTA变换数量
}

# 评估配置
EVAL_CONFIG = {
    'metrics': ['f1_score', 'precision', 'recall', 'accuracy'],
    'average': 'binary',  # 二分类评估
}

# 日志配置
LOG_CONFIG = {
    'log_dir': os.path.join(PROJECT_ROOT, 'logs'),
    'log_level': 'INFO',
    'save_interval': 10,  # 每10个epoch保存一次模型
}

# 创建必要的目录
for config in [DATA_CONFIG, LOG_CONFIG]:
    for key, path in config.items():
        if 'dir' in key and not os.path.exists(path):
            os.makedirs(path, exist_ok=True)