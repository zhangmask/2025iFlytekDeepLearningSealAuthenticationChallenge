import torch
import sys
sys.path.append('src')
from siamese_model import create_siamese_model

print("开始测试模型创建...")

try:
    # 测试模型创建
    print("创建孪生网络模型...")
    model = create_siamese_model()
    print(f"模型创建成功! 参数数量: {sum(p.numel() for p in model.parameters())}")
    
    # 测试模型前向传播
    print("测试模型前向传播...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # 创建测试输入
    batch_size = 2
    img1 = torch.randn(batch_size, 3, 224, 224).to(device)
    img2 = torch.randn(batch_size, 3, 224, 224).to(device)
    
    print(f"输入张量形状: img1={img1.shape}, img2={img2.shape}")
    
    # 前向传播
    with torch.no_grad():
        output = model(img1, img2)
        print(f"输出形状: {output.shape}")
        print(f"输出值: {output}")
    
    print("模型测试成功!")
    
except Exception as e:
    print(f"模型测试失败: {e}")
    import traceback
    traceback.print_exc()