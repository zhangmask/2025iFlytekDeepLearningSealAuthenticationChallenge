#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
创建比赛提交文件的打包脚本
"""

import os
import zipfile
import shutil
from datetime import datetime

def create_submission_zip():
    """
    创建比赛提交的zip文件
    """
    # 项目根目录
    project_root = os.path.dirname(os.path.abspath(__file__))
    
    # 创建临时目录用于组织文件
    temp_dir = os.path.join(project_root, "temp_submission")
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
    os.makedirs(temp_dir)
    
    try:
        # 1. 复制submit目录下的核心文件
        submit_src = os.path.join(project_root, "submit", "submit")
        submit_dst = os.path.join(temp_dir, "submit")
        if os.path.exists(submit_src):
            shutil.copytree(submit_src, submit_dst)
            print(f"✓ 复制submit目录: {submit_src} -> {submit_dst}")
        
        # 2. 复制主要源代码文件
        src_files = [
            "src/siamese_model.py",
            "src/siamese_train.py", 
            "src/siamese_inference.py",
            "src/data_loader.py",
            "src/config.py",
            "src/utils.py",
            "src/evaluate.py"
        ]
        
        src_dst = os.path.join(temp_dir, "src")
        os.makedirs(src_dst, exist_ok=True)
        
        for src_file in src_files:
            src_path = os.path.join(project_root, src_file)
            if os.path.exists(src_path):
                dst_path = os.path.join(temp_dir, src_file)
                os.makedirs(os.path.dirname(dst_path), exist_ok=True)
                shutil.copy2(src_path, dst_path)
                print(f"✓ 复制源代码: {src_file}")
        
        # 3. 复制配置和文档文件
        config_files = [
            "requirements.txt",
            "README.md",
            "run.py",
            "quick_start.py"
        ]
        
        for config_file in config_files:
            src_path = os.path.join(project_root, config_file)
            if os.path.exists(src_path):
                dst_path = os.path.join(temp_dir, config_file)
                shutil.copy2(src_path, dst_path)
                print(f"✓ 复制配置文件: {config_file}")
        
        # 4. 复制模型权重文件（如果存在更新的模型）
        models_src = os.path.join(project_root, "models")
        if os.path.exists(models_src):
            models_dst = os.path.join(temp_dir, "models")
            shutil.copytree(models_src, models_dst)
            print(f"✓ 复制模型目录: {models_src}")
        
        # 5. 复制测试脚本
        test_files = [
            "test_siamese_train.py",
            "test_inference.py"
        ]
        
        for test_file in test_files:
            src_path = os.path.join(project_root, test_file)
            if os.path.exists(src_path):
                dst_path = os.path.join(temp_dir, test_file)
                shutil.copy2(src_path, dst_path)
                print(f"✓ 复制测试文件: {test_file}")
        
        # 6. 创建提交说明文件
        submission_info = f"""
# 印章鉴伪深度学习项目提交文件

## 提交时间
{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## 项目结构
- submit/: 比赛要求的提交文件
  - model.py: 模型定义文件（基于RepViT的孪生网络）
  - model_weights.pth: 训练好的模型权重
- src/: 源代码文件
  - siamese_model.py: 孪生网络模型实现
  - siamese_train.py: 训练脚本
  - siamese_inference.py: 推理脚本
  - data_loader.py: 数据加载器
  - config.py: 配置文件
  - utils.py: 工具函数
  - evaluate.py: 评估脚本
- models/: 训练过程中保存的模型文件
- requirements.txt: 依赖包列表
- README.md: 项目说明文档
- run.py: 主运行脚本
- quick_start.py: 快速开始脚本

## 模型特点
- 使用RepViT作为特征提取backbone
- 孪生网络架构，适合印章相似性比较
- 对比损失函数优化
- 数据增强和正则化技术
- 交叉验证训练策略

## 运行方式
1. 安装依赖: pip install -r requirements.txt
2. 快速测试: python quick_start.py
3. 完整训练: python test_siamese_train.py
4. 模型推理: python test_inference.py
"""
        
        with open(os.path.join(temp_dir, "SUBMISSION_INFO.md"), 'w', encoding='utf-8') as f:
            f.write(submission_info)
        print("✓ 创建提交说明文件")
        
        # 7. 创建zip文件
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        zip_filename = f"seal_verification_submission_{timestamp}.zip"
        zip_path = os.path.join(project_root, zip_filename)
        
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for root, dirs, files in os.walk(temp_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    arcname = os.path.relpath(file_path, temp_dir)
                    zipf.write(file_path, arcname)
                    
        print(f"\n🎉 成功创建提交文件: {zip_filename}")
        print(f"📁 文件路径: {zip_path}")
        
        # 显示zip文件信息
        zip_size = os.path.getsize(zip_path) / (1024 * 1024)  # MB
        print(f"📊 文件大小: {zip_size:.2f} MB")
        
        # 列出zip文件内容
        print("\n📋 打包文件列表:")
        with zipfile.ZipFile(zip_path, 'r') as zipf:
            file_list = zipf.namelist()
            for file_name in sorted(file_list):
                print(f"  - {file_name}")
        
        return zip_path
        
    finally:
        # 清理临时目录
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
            print(f"\n🧹 清理临时目录: {temp_dir}")

if __name__ == "__main__":
    print("🚀 开始创建比赛提交文件...\n")
    try:
        zip_path = create_submission_zip()
        print(f"\n✅ 提交文件创建完成!")
        print(f"📦 请提交文件: {os.path.basename(zip_path)}")
    except Exception as e:
        print(f"\n❌ 创建提交文件时出错: {str(e)}")
        import traceback
        traceback.print_exc()