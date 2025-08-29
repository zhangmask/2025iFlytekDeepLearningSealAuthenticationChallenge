import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'submit'))
from submit.model import model_class
import math

class AttentionModule(nn.Module):
    """注意力模块"""
    def __init__(self, in_channels, reduction=16):
        super(AttentionModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        b, c, _, _ = x.size()
        
        # 通道注意力
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        
        attention = avg_out + max_out
        attention = attention.view(b, c, 1, 1)
        
        return x * attention.expand_as(x)

class FeatureFusionModule(nn.Module):
    """特征融合模块"""
    def __init__(self, feature_dim):
        super(FeatureFusionModule, self).__init__()
        self.feature_dim = feature_dim
        
        # 特征变换层
        self.transform = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )
        
        # 相似度计算层
        self.similarity_net = nn.Sequential(
            nn.Linear(feature_dim * 4, feature_dim),  # 拼接(2x)、差值、元素乘积
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(feature_dim, feature_dim // 2),
            nn.BatchNorm1d(feature_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2)
        )
        
    def forward(self, feat1, feat2):
        # 特征变换
        feat1 = self.transform(feat1)
        feat2 = self.transform(feat2)
        
        # 多种特征融合方式
        concat_feat = torch.cat([feat1, feat2], dim=1)  # 拼接
        diff_feat = torch.abs(feat1 - feat2)  # 差值
        mult_feat = feat1 * feat2  # 元素乘积
        
        # 融合所有特征
        fused_feat = torch.cat([concat_feat, diff_feat, mult_feat], dim=1)
        
        return self.similarity_net(fused_feat)

class SiameseRepViT(nn.Module):
    """基于RepViT的孪生网络"""
    def __init__(self, num_classes=2, pretrained=True):
        super(SiameseRepViT, self).__init__()
        
        # 使用RepViT作为特征提取backbone
        self.backbone = model_class(pretrained=pretrained, num_classes=1000, distillation=False)
        
        # RepViT最后一层的输出通道数是320
        feature_dim = 320
        
        # 添加注意力模块
        self.attention = AttentionModule(feature_dim)
        
        # 全局平均池化
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # 特征投影层
        self.feature_projector = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True)
        )
        
        # 特征融合模块
        self.fusion_module = FeatureFusionModule(256)
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),  # fusion_module输出维度的一半
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),  # 二分类，输出1个值
            nn.Sigmoid()
        )
        
        # 初始化权重
        self._initialize_weights()
        
    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def extract_features(self, x):
        """提取特征"""
        # 通过RepViT backbone的各个层提取特征
        # 遍历backbone的features模块
        for layer in self.backbone.features:
            x = layer(x)
        
        # 应用注意力机制
        x = self.attention(x)
        
        # 全局平均池化（RepViT内部已经有了，但我们重新应用以确保一致性）
        x = self.global_pool(x)
        features = x.view(x.size(0), -1)
        
        # 特征投影
        features = self.feature_projector(features)
        
        return features
    
    def forward(self, img1, img2):
        """前向传播"""
        # 提取两张图像的特征
        feat1 = self.extract_features(img1)
        feat2 = self.extract_features(img2)
        
        # 特征融合
        fused_features = self.fusion_module(feat1, feat2)
        
        # 分类
        output = self.classifier(fused_features)
        
        return output.squeeze(1)  # 移除最后一个维度
    
    def get_embedding(self, x):
        """获取图像嵌入向量"""
        return self.extract_features(x)

class ContrastiveLoss(nn.Module):
    """对比损失函数"""
    def __init__(self, margin=1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin
        
    def forward(self, output, target):
        # output: 模型输出的相似度分数 [0, 1]
        # target: 真实标签 (1表示相似，0表示不相似)
        
        # 将相似度分数转换为距离
        distance = 1 - output
        
        # 对比损失
        loss_positive = target * torch.pow(distance, 2)
        loss_negative = (1 - target) * torch.pow(torch.clamp(self.margin - distance, min=0.0), 2)
        
        loss = 0.5 * (loss_positive + loss_negative)
        return loss.mean()

class FocalLoss(nn.Module):
    """Focal Loss用于处理类别不平衡"""
    def __init__(self, alpha=1, gamma=2):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        
    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()

class CombinedLoss(nn.Module):
    """组合损失函数"""
    def __init__(self, contrastive_weight=0.3, focal_weight=0.7, margin=1.0):
        super(CombinedLoss, self).__init__()
        self.contrastive_loss = ContrastiveLoss(margin=margin)
        self.focal_loss = FocalLoss()
        self.contrastive_weight = contrastive_weight
        self.focal_weight = focal_weight
        
    def forward(self, output, target):
        contrastive = self.contrastive_loss(output, target)
        focal = self.focal_loss(output, target)
        
        total_loss = self.contrastive_weight * contrastive + self.focal_weight * focal
        return total_loss, contrastive, focal

def create_siamese_model(num_classes=2, pretrained=True):
    """创建孪生网络模型"""
    return SiameseRepViT(num_classes=num_classes, pretrained=pretrained)