# test_best_model.py
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import os
import argparse
from tqdm import tqdm

def test_best_model():
    # 配置参数（需要与训练时一致）
    model_path = "/root/autodl-tmp/gemma_sd/results/dualpathdiffuse_results/dualpathdiffuse_cub_resnet50_448_syn1/best_model.pth"
    dataset_root = "/root/autodl-tmp/dataset/origin"
    dataset_name = "CUB_200_2011"
    num_classes = 200
    batch_size = 32
    
    # 图像变换（与训练时一致）
    test_transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.CenterCrop((448, 448)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    
    # 加载测试数据集
    test_dir = os.path.join(dataset_root, dataset_name, 'test')
    test_set = ImageFolder(test_dir, transform=test_transform)
    testloader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=4)
    
    # 加载模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = torchvision.models.resnet50(weights=None)
    net.fc = nn.Linear(net.fc.in_features, num_classes)
    
    # 加载训练好的权重
    checkpoint = torch.load(model_path)
    if 'net' in checkpoint:
        net.load_state_dict(checkpoint['net'])
    else:
        net.load_state_dict(checkpoint)
    
    net = net.to(device)
    net.eval()
    
    # 测试
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in tqdm(testloader, desc="Testing"):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = net(inputs)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    accuracy = 100. * correct / total
    print(f"\n📊 Best Model Test Results:")
    print(f"✅ Test Accuracy: {accuracy:.2f}%")
    print(f"✅ Correct/Total: {correct}/{total}")
    
    return accuracy

if __name__ == "__main__":
    test_best_model()