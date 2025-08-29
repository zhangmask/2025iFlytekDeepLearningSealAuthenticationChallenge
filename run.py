#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
印章鉴伪挑战赛主运行脚本
提供训练、推理、评估等功能的统一入口
"""

import os
import sys
import argparse
from pathlib import Path

# 添加src目录到Python路径
src_dir = Path(__file__).parent / 'src'
sys.path.insert(0, str(src_dir))

from utils import setup_logging, ensure_dir, Timer, format_time
from config import PROJECT_ROOT, DATA_CONFIG, MODEL_CONFIG, TRAIN_CONFIG


def run_training(args):
    """
    运行训练
    
    Args:
        args: 命令行参数
    """
    print("\n=== 开始训练 ===")
    
    # 导入训练模块
    from train import main as train_main
    
    # 构建训练参数
    train_args = [
        '--mode', args.train_mode,
        '--epochs', str(args.epochs),
        '--batch_size', str(args.batch_size),
        '--learning_rate', str(args.learning_rate)
    ]
    
    if args.resume:
        train_args.extend(['--resume', args.resume])
    
    # 运行训练
    with Timer() as timer:
        train_main(train_args)
    
    print(f"训练完成，耗时: {format_time(timer.elapsed())}")


def run_inference(args):
    """
    运行推理
    
    Args:
        args: 命令行参数
    """
    print("\n=== 开始推理 ===")
    
    # 导入推理模块
    from inference import main as inference_main
    
    # 构建推理参数
    inference_args = [
        '--model_path', args.model_path,
        '--test_file', args.test_file,
        '--output_dir', args.output_dir,
        '--batch_size', str(args.batch_size)
    ]
    
    # 运行推理
    with Timer() as timer:
        inference_main(inference_args)
    
    print(f"推理完成，耗时: {format_time(timer.elapsed())}")


def run_evaluation(args):
    """
    运行评估
    
    Args:
        args: 命令行参数
    """
    print("\n=== 开始评估 ===")
    
    # 导入评估模块
    from evaluate import main as evaluate_main
    
    # 构建评估参数
    eval_args = [
        '--predictions_file', args.predictions_file,
        '--output_dir', args.output_dir
    ]
    
    if args.ground_truth_file:
        eval_args.extend(['--ground_truth_file', args.ground_truth_file])
    
    # 运行评估
    with Timer() as timer:
        evaluate_main(eval_args)
    
    print(f"评估完成，耗时: {format_time(timer.elapsed())}")


def run_data_analysis(args):
    """
    运行数据分析
    
    Args:
        args: 命令行参数
    """
    print("\n=== 开始数据分析 ===")
    
    from utils import analyze_data_distribution
    import glob
    
    # 获取所有训练数据文件
    data_files = glob.glob(os.path.join(DATA_CONFIG['train_data_dir'], '*.json'))
    
    if not data_files:
        print("未找到训练数据文件")
        return
    
    output_dir = args.output_dir or os.path.join(PROJECT_ROOT, 'analysis')
    
    with Timer() as timer:
        analyze_data_distribution(data_files, output_dir)
    
    print(f"数据分析完成，耗时: {format_time(timer.elapsed())}")


def run_full_pipeline(args):
    """
    运行完整流程：训练 -> 推理 -> 评估
    
    Args:
        args: 命令行参数
    """
    print("\n=== 开始完整流程 ===")
    
    total_timer = Timer()
    total_timer.start()
    
    try:
        # 1. 训练
        if not args.skip_training:
            run_training(args)
        
        # 2. 推理
        if args.test_file and not args.skip_inference:
            # 使用最新的模型进行推理
            if not args.model_path:
                model_dir = DATA_CONFIG['model_save_dir']
                model_files = glob.glob(os.path.join(model_dir, '*.pth'))
                if model_files:
                    args.model_path = max(model_files, key=os.path.getctime)
                    print(f"使用模型: {args.model_path}")
                else:
                    print("未找到训练好的模型")
                    return
            
            run_inference(args)
        
        # 3. 评估
        if not args.skip_evaluation:
            # 使用推理结果进行评估
            if not args.predictions_file:
                output_dir = args.output_dir or DATA_CONFIG['output_dir']
                pred_files = glob.glob(os.path.join(output_dir, '*_predictions.json'))
                if pred_files:
                    args.predictions_file = max(pred_files, key=os.path.getctime)
                    print(f"使用预测文件: {args.predictions_file}")
            
            if args.predictions_file:
                run_evaluation(args)
    
    except Exception as e:
        print(f"流程执行出错: {e}")
        return
    
    total_time = total_timer.stop()
    print(f"\n完整流程执行完成，总耗时: {format_time(total_time)}")


def setup_environment():
    """
    设置运行环境
    """
    # 创建必要的目录
    ensure_dir(DATA_CONFIG['model_save_dir'])
    ensure_dir(DATA_CONFIG['output_dir'])
    ensure_dir(os.path.join(PROJECT_ROOT, 'logs'))
    
    # 设置日志
    log_file = os.path.join(PROJECT_ROOT, 'logs', 'run.log')
    logger = setup_logging('INFO', log_file)
    
    return logger


def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(description='印章鉴伪挑战赛运行脚本')
    
    # 子命令
    subparsers = parser.add_subparsers(dest='command', help='可用命令')
    
    # 训练命令
    train_parser = subparsers.add_parser('train', help='训练模型')
    train_parser.add_argument('--train_mode', choices=['cv', 'full'], default='cv',
                            help='训练模式: cv(交叉验证) 或 full(全数据训练)')
    train_parser.add_argument('--epochs', type=int, default=TRAIN_CONFIG['epochs'],
                            help='训练轮数')
    train_parser.add_argument('--batch_size', type=int, default=TRAIN_CONFIG['batch_size'],
                            help='批量大小')
    train_parser.add_argument('--learning_rate', type=float, default=TRAIN_CONFIG['learning_rate'],
                            help='学习率')
    train_parser.add_argument('--resume', type=str, help='恢复训练的模型路径')
    
    # 推理命令
    inference_parser = subparsers.add_parser('inference', help='模型推理')
    inference_parser.add_argument('--model_path', type=str, required=True,
                                help='模型文件路径')
    inference_parser.add_argument('--test_file', type=str, required=True,
                                help='测试数据文件路径')
    inference_parser.add_argument('--output_dir', type=str, default=DATA_CONFIG['output_dir'],
                                help='输出目录')
    inference_parser.add_argument('--batch_size', type=int, default=32,
                                help='推理批量大小')
    
    # 评估命令
    eval_parser = subparsers.add_parser('evaluate', help='模型评估')
    eval_parser.add_argument('--predictions_file', type=str, required=True,
                           help='预测结果文件路径')
    eval_parser.add_argument('--ground_truth_file', type=str,
                           help='真实标签文件路径（可选）')
    eval_parser.add_argument('--output_dir', type=str, default=DATA_CONFIG['output_dir'],
                           help='输出目录')
    
    # 数据分析命令
    analysis_parser = subparsers.add_parser('analyze', help='数据分析')
    analysis_parser.add_argument('--output_dir', type=str,
                               help='分析结果输出目录')
    
    # 完整流程命令
    pipeline_parser = subparsers.add_parser('pipeline', help='运行完整流程')
    pipeline_parser.add_argument('--train_mode', choices=['cv', 'full'], default='cv',
                               help='训练模式')
    pipeline_parser.add_argument('--epochs', type=int, default=TRAIN_CONFIG['epochs'],
                               help='训练轮数')
    pipeline_parser.add_argument('--batch_size', type=int, default=TRAIN_CONFIG['batch_size'],
                               help='批量大小')
    pipeline_parser.add_argument('--learning_rate', type=float, default=TRAIN_CONFIG['learning_rate'],
                               help='学习率')
    pipeline_parser.add_argument('--test_file', type=str,
                               help='测试数据文件路径')
    pipeline_parser.add_argument('--model_path', type=str,
                               help='指定模型路径（可选）')
    pipeline_parser.add_argument('--predictions_file', type=str,
                               help='指定预测文件路径（可选）')
    pipeline_parser.add_argument('--ground_truth_file', type=str,
                               help='真实标签文件路径（可选）')
    pipeline_parser.add_argument('--output_dir', type=str, default=DATA_CONFIG['output_dir'],
                               help='输出目录')
    pipeline_parser.add_argument('--skip_training', action='store_true',
                               help='跳过训练步骤')
    pipeline_parser.add_argument('--skip_inference', action='store_true',
                               help='跳过推理步骤')
    pipeline_parser.add_argument('--skip_evaluation', action='store_true',
                               help='跳过评估步骤')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # 设置环境
    logger = setup_environment()
    
    # 显示配置信息
    print("\n=== 印章鉴伪挑战赛 ===")
    print(f"项目根目录: {PROJECT_ROOT}")
    print(f"训练数据目录: {DATA_CONFIG['train_data_dir']}")
    print(f"模型保存目录: {DATA_CONFIG['model_save_dir']}")
    print(f"输出目录: {DATA_CONFIG['output_dir']}")
    
    # 执行对应命令
    try:
        if args.command == 'train':
            run_training(args)
        elif args.command == 'inference':
            run_inference(args)
        elif args.command == 'evaluate':
            run_evaluation(args)
        elif args.command == 'analyze':
            run_data_analysis(args)
        elif args.command == 'pipeline':
            run_full_pipeline(args)
        else:
            print(f"未知命令: {args.command}")
            parser.print_help()
    
    except KeyboardInterrupt:
        print("\n用户中断执行")
    except Exception as e:
        print(f"执行出错: {e}")
        logger.error(f"执行出错: {e}", exc_info=True)


if __name__ == '__main__':
    main()