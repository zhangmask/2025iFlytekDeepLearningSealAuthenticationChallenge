#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
印章鉴伪项目快速启动脚本
提供简化的操作界面，适合初学者使用
"""

import os
import sys
import subprocess
from pathlib import Path

# 添加src目录到Python路径
src_dir = Path(__file__).parent / 'src'
sys.path.insert(0, str(src_dir))

from config import PROJECT_ROOT, DATA_CONFIG


def check_environment():
    """
    检查运行环境
    
    Returns:
        bool: 环境是否正常
    """
    print("检查运行环境...")
    
    # 检查Python版本
    if sys.version_info < (3, 8):
        print("❌ Python版本过低，需要Python 3.8+")
        return False
    print(f"✅ Python版本: {sys.version.split()[0]}")
    
    # 检查依赖包
    required_packages = ['torch', 'torchvision', 'timm', 'opencv-python', 'scikit-learn']
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
            print(f"✅ {package}: 已安装")
        except ImportError:
            missing_packages.append(package)
            print(f"❌ {package}: 未安装")
    
    if missing_packages:
        print(f"\n缺少依赖包: {', '.join(missing_packages)}")
        print("请运行: pip install -r requirements.txt")
        return False
    
    # 检查数据目录
    train_data_dir = DATA_CONFIG['train_data_dir']
    if not os.path.exists(train_data_dir):
        print(f"❌ 训练数据目录不存在: {train_data_dir}")
        return False
    print(f"✅ 训练数据目录: {train_data_dir}")
    
    # 检查训练数据文件
    import glob
    json_files = glob.glob(os.path.join(train_data_dir, '*.json'))
    if not json_files:
        print(f"❌ 未找到训练数据文件 (*.json)")
        return False
    print(f"✅ 找到 {len(json_files)} 个训练数据文件")
    
    print("\n✅ 环境检查通过！\n")
    return True


def install_dependencies():
    """
    安装依赖包
    """
    print("安装依赖包...")
    try:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'], 
                      check=True)
        print("✅ 依赖包安装完成")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ 依赖包安装失败: {e}")
        return False


def run_quick_training():
    """
    运行快速训练（较少的epoch，用于测试）
    """
    print("开始快速训练（10个epoch，用于测试）...")
    try:
        subprocess.run([
            sys.executable, 'run.py', 'train',
            '--train_mode', 'cv',
            '--epochs', '10',
            '--batch_size', '8'
        ], check=True)
        print("✅ 快速训练完成")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ 训练失败: {e}")
        return False


def run_full_training():
    """
    运行完整训练
    """
    print("开始完整训练（50个epoch）...")
    try:
        subprocess.run([
            sys.executable, 'run.py', 'train',
            '--train_mode', 'cv',
            '--epochs', '50',
            '--batch_size', '16'
        ], check=True)
        print("✅ 完整训练完成")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ 训练失败: {e}")
        return False


def run_data_analysis():
    """
    运行数据分析
    """
    print("开始数据分析...")
    try:
        subprocess.run([
            sys.executable, 'run.py', 'analyze'
        ], check=True)
        print("✅ 数据分析完成")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ 数据分析失败: {e}")
        return False


def show_menu():
    """
    显示主菜单
    """
    print("\n" + "="*50)
    print("🔍 印章鉴伪挑战赛 - 快速启动")
    print("="*50)
    print("1. 检查环境")
    print("2. 安装依赖包")
    print("3. 数据分析")
    print("4. 快速训练 (10 epochs, 测试用)")
    print("5. 完整训练 (50 epochs)")
    print("6. 查看项目结构")
    print("7. 查看使用说明")
    print("0. 退出")
    print("="*50)


def show_project_structure():
    """
    显示项目结构
    """
    print("\n📁 项目结构:")
    print("""
基于深度学习的印章鉴伪挑战赛/
├── src/                    # 源代码目录
│   ├── config.py          # 配置文件
│   ├── data_loader.py     # 数据加载模块
│   ├── train.py           # 训练脚本
│   ├── inference.py       # 推理脚本
│   ├── evaluate.py        # 评估工具
│   └── utils.py           # 工具函数
├── train_data/            # 训练数据目录
├── models/                # 模型保存目录
├── outputs/               # 输出结果目录
├── run.py                 # 主运行脚本
├── quick_start.py         # 快速启动脚本
├── requirements.txt       # 依赖包列表
└── README.md              # 项目说明文档
    """)


def show_usage_guide():
    """
    显示使用说明
    """
    print("\n📖 使用说明:")
    print("""
1. 首次使用:
   - 运行 "1. 检查环境" 确保环境正常
   - 如有缺失依赖，运行 "2. 安装依赖包"

2. 数据准备:
   - 确保训练数据在 train_data/train_data/ 目录下
   - 数据格式为JSON文件，包含图像对信息

3. 模型训练:
   - 初学者建议先运行 "4. 快速训练" 测试流程
   - 正式训练使用 "5. 完整训练"

4. 高级用法:
   - 使用 run.py 脚本进行更精细的控制
   - 查看 README.md 获取详细文档

5. 常用命令:
   - 训练: python run.py train --train_mode cv --epochs 50
   - 推理: python run.py inference --model_path models/best_model.pth --test_file test.json
   - 评估: python run.py evaluate --predictions_file outputs/predictions.json
    """)


def main():
    """
    主函数
    """
    print("🚀 欢迎使用印章鉴伪挑战赛项目！")
    
    while True:
        show_menu()
        
        try:
            choice = input("\n请选择操作 (0-7): ").strip()
            
            if choice == '0':
                print("👋 再见！")
                break
            elif choice == '1':
                check_environment()
            elif choice == '2':
                install_dependencies()
            elif choice == '3':
                run_data_analysis()
            elif choice == '4':
                if check_environment():
                    run_quick_training()
                else:
                    print("请先解决环境问题")
            elif choice == '5':
                if check_environment():
                    confirm = input("完整训练需要较长时间，确认继续？(y/N): ")
                    if confirm.lower() == 'y':
                        run_full_training()
                else:
                    print("请先解决环境问题")
            elif choice == '6':
                show_project_structure()
            elif choice == '7':
                show_usage_guide()
            else:
                print("❌ 无效选择，请重新输入")
                
        except KeyboardInterrupt:
            print("\n\n👋 用户中断，再见！")
            break
        except Exception as e:
            print(f"❌ 发生错误: {e}")
        
        input("\n按回车键继续...")


if __name__ == '__main__':
    main()