import sys
sys.path.append('src')
import torch
from train import SealAuthenticationModel
from config import MODEL_CONFIG
import os

# 创建一个简单的测试模型
print('Creating test model...')
model = SealAuthenticationModel()
model.eval()

# 保存模型用于测试推理
model_dir = 'models'
os.makedirs(model_dir, exist_ok=True)
model_path = os.path.join(model_dir, 'test_model.pth')

torch.save({
    'model_state_dict': model.state_dict(),
    'model_config': MODEL_CONFIG,
    'epoch': 1,
    'best_f1': 0.5
}, model_path)

print(f'Test model saved to: {model_path}')
print('Model creation completed!')