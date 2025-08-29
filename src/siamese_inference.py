import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import os
import json
from tqdm import tqdm
import argparse
from PIL import Image
import torchvision.transforms as transforms

from siamese_model import create_siamese_model
from data_loader import SiameseSealDataset, get_transforms
from config import *

class TTATransforms:
    """测试时增强变换"""
    def __init__(self, input_size=224):
        self.input_size = input_size
        self.base_transform = transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # TTA变换列表
        self.tta_transforms = [
            # 原始图像
            transforms.Compose([
                transforms.Resize((input_size, input_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ]),
            # 水平翻转
            transforms.Compose([
                transforms.Resize((input_size, input_size)),
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ]),
            # 轻微旋转
            transforms.Compose([
                transforms.Resize((input_size, input_size)),
                transforms.RandomRotation(degrees=5),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ]),
            # 颜色调整
            transforms.Compose([
                transforms.Resize((input_size, input_size)),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        ]
    
    def __call__(self, img1, img2, use_tta=True):
        """应用TTA变换"""
        if not use_tta:
            return [(self.base_transform(img1), self.base_transform(img2))]
        
        augmented_pairs = []
        for transform in self.tta_transforms:
            aug_img1 = transform(img1)
            aug_img2 = transform(img2)
            augmented_pairs.append((aug_img1, aug_img2))
        
        return augmented_pairs

class SiameseInferenceDataset:
    """孪生网络推理数据集"""
    def __init__(self, image_pairs, data_dir, tta_transforms=None, use_tta=True):
        self.image_pairs = image_pairs
        self.data_dir = data_dir
        self.tta_transforms = tta_transforms
        self.use_tta = use_tta
        
        if self.tta_transforms is None:
            self.tta_transforms = TTATransforms()
    
    def __len__(self):
        return len(self.image_pairs)
    
    def __getitem__(self, idx):
        img1_path, img2_path = self.image_pairs[idx]
        
        # 加载图像
        img1_full_path = os.path.join(self.data_dir, img1_path)
        img2_full_path = os.path.join(self.data_dir, img2_path)
        
        img1 = Image.open(img1_full_path).convert('RGB')
        img2 = Image.open(img2_full_path).convert('RGB')
        
        # 应用TTA变换
        augmented_pairs = self.tta_transforms(img1, img2, self.use_tta)
        
        return augmented_pairs, (img1_path, img2_path)

def load_test_data(test_json_path, data_dir):
    """加载测试数据"""
    with open(test_json_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    
    image_pairs = []
    pair_ids = []
    
    for pair_id, pair_info in test_data.items():
        img1_path = pair_info['img1']
        img2_path = pair_info['img2']
        image_pairs.append((img1_path, img2_path))
        pair_ids.append(pair_id)
    
    return image_pairs, pair_ids

def predict_with_tta(model, img_pairs, device):
    """使用TTA进行预测"""
    model.eval()
    all_predictions = []
    
    with torch.no_grad():
        for augmented_pairs in img_pairs:
            tta_predictions = []
            
            for img1, img2 in augmented_pairs:
                img1 = img1.unsqueeze(0).to(device)
                img2 = img2.unsqueeze(0).to(device)
                
                output = model(img1, img2)
                prediction = torch.sigmoid(output).cpu().numpy()[0]
                tta_predictions.append(prediction)
            
            # 平均TTA预测结果
            avg_prediction = np.mean(tta_predictions)
            all_predictions.append(avg_prediction)
    
    return np.array(all_predictions)

def ensemble_predict(models, test_loader, device, use_tta=True):
    """集成预测"""
    all_ensemble_predictions = []
    
    for batch_idx, (img_pairs_batch, pair_paths_batch) in enumerate(tqdm(test_loader, desc='推理中')):
        batch_predictions = []
        
        # 对每个模型进行预测
        for model in models:
            if use_tta:
                batch_pred = predict_with_tta(model, img_pairs_batch, device)
            else:
                model.eval()
                with torch.no_grad():
                    batch_pred = []
                    for img_pairs in img_pairs_batch:
                        # 只使用第一个变换（原始图像）
                        img1, img2 = img_pairs[0]
                        img1 = img1.unsqueeze(0).to(device)
                        img2 = img2.unsqueeze(0).to(device)
                        
                        output = model(img1, img2)
                        prediction = torch.sigmoid(output).cpu().numpy()[0]
                        batch_pred.append(prediction)
                    batch_pred = np.array(batch_pred)
            
            batch_predictions.append(batch_pred)
        
        # 集成预测结果（平均）
        ensemble_pred = np.mean(batch_predictions, axis=0)
        all_ensemble_predictions.extend(ensemble_pred)
    
    return np.array(all_ensemble_predictions)

def load_models(model_paths, device):
    """加载多个模型用于集成"""
    models = []
    
    for model_path in model_paths:
        if os.path.exists(model_path):
            print(f"加载模型: {model_path}")
            model = create_siamese_model(num_classes=2, pretrained=False)
            
            checkpoint = torch.load(model_path, map_location=device)
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            
            model = model.to(device)
            model.eval()
            models.append(model)
        else:
            print(f"模型文件不存在: {model_path}")
    
    return models

def inference(test_json_path, data_dir, model_paths, output_path, use_tta=True, threshold=0.5):
    """主推理函数"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载测试数据
    print("加载测试数据...")
    image_pairs, pair_ids = load_test_data(test_json_path, data_dir)
    print(f"测试样本数: {len(image_pairs)}")
    
    # 创建数据集和数据加载器
    tta_transforms = TTATransforms(input_size=224)
    test_dataset = SiameseInferenceDataset(image_pairs, data_dir, tta_transforms, use_tta)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2)
    
    # 加载模型
    print("加载模型...")
    models = load_models(model_paths, device)
    
    if not models:
        print("没有成功加载任何模型")
        return
    
    print(f"成功加载 {len(models)} 个模型")
    
    # 进行预测
    print("开始推理...")
    predictions = ensemble_predict(models, test_loader, device, use_tta)
    
    # 转换为二进制预测
    binary_predictions = (predictions > threshold).astype(int)
    
    # 创建结果DataFrame
    results_df = pd.DataFrame({
        'pair_id': pair_ids,
        'img1': [pair[0] for pair in image_pairs],
        'img2': [pair[1] for pair in image_pairs],
        'probability': predictions,
        'prediction': binary_predictions
    })
    
    # 保存结果
    results_df.to_csv(output_path, index=False, encoding='utf-8')
    print(f"预测结果已保存到: {output_path}")
    
    # 打印统计信息
    positive_count = np.sum(binary_predictions)
    total_count = len(binary_predictions)
    print(f"预测统计:")
    print(f"  正样本: {positive_count} ({positive_count/total_count*100:.1f}%)")
    print(f"  负样本: {total_count-positive_count} ({(total_count-positive_count)/total_count*100:.1f}%)")
    print(f"  平均概率: {np.mean(predictions):.4f}")
    print(f"  概率标准差: {np.std(predictions):.4f}")
    
    return results_df

def main():
    parser = argparse.ArgumentParser(description='孪生网络印章鉴伪推理')
    parser.add_argument('--test_json', type=str, required=True, help='测试数据JSON文件路径')
    parser.add_argument('--data_dir', type=str, default=SUBMIT_DIR, help='测试图像目录')
    parser.add_argument('--model_paths', type=str, nargs='+', required=True, help='模型文件路径列表')
    parser.add_argument('--output', type=str, default='predictions.csv', help='输出文件路径')
    parser.add_argument('--use_tta', action='store_true', default=True, help='是否使用测试时增强')
    parser.add_argument('--threshold', type=float, default=0.5, help='分类阈值')
    
    args = parser.parse_args()
    
    # 执行推理
    results = inference(
        test_json_path=args.test_json,
        data_dir=args.data_dir,
        model_paths=args.model_paths,
        output_path=args.output,
        use_tta=args.use_tta,
        threshold=args.threshold
    )
    
    print("推理完成！")

if __name__ == '__main__':
    main()