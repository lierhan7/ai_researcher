"""
MNIST 分类器训练脚本

完整的训练流程，包括数据加载、模型训练、验证和保存。
"""

import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
import time

from model import MLP, get_model


def get_data_loaders(
    batch_size: int = 64,
    data_dir: str = './data'
) -> Tuple[DataLoader, DataLoader]:
    """获取 MNIST 数据加载器
    
    Args:
        batch_size: 批次大小
        data_dir: 数据存储目录
    
    Returns:
        (train_loader, test_loader)
    """
    # 数据转换
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # MNIST 均值和标准差
    ])
    
    # 下载并加载训练集
    train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform
    )
    
    # 下载并加载测试集
    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )
    
    return train_loader, test_loader


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: str
) -> Tuple[float, float]:
    """训练一个 epoch
    
    Args:
        model: 模型
        train_loader: 训练数据加载器
        criterion: 损失函数
        optimizer: 优化器
        device: 设备
    
    Returns:
        (平均损失, 准确率)
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        
        # 前向传播
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 统计
        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += target.size(0)
    
    avg_loss = total_loss / len(train_loader)
    accuracy = 100.0 * correct / total
    
    return avg_loss, accuracy


def evaluate(
    model: nn.Module,
    test_loader: DataLoader,
    criterion: nn.Module,
    device: str
) -> Tuple[float, float]:
    """评估模型
    
    Args:
        model: 模型
        test_loader: 测试数据加载器
        criterion: 损失函数
        device: 设备
    
    Returns:
        (平均损失, 准确率)
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            
            output = model(data)
            loss = criterion(output, target)
            
            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
    
    avg_loss = total_loss / len(test_loader)
    accuracy = 100.0 * correct / total
    
    return avg_loss, accuracy


def train(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int = 10,
    learning_rate: float = 0.001,
    device: str = 'cpu',
    save_dir: str = './results'
) -> Dict[str, List[float]]:
    """完整训练流程
    
    Args:
        model: 模型
        train_loader: 训练数据加载器
        test_loader: 测试数据加载器
        epochs: 训练轮数
        learning_rate: 学习率
        device: 设备
        save_dir: 保存目录
    
    Returns:
        训练历史
    """
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # 训练历史
    history = {
        'train_loss': [],
        'train_acc': [],
        'test_loss': [],
        'test_acc': []
    }
    
    print(f"开始训练...")
    print(f"设备: {device}")
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print("=" * 60)
    
    best_acc = 0.0
    start_time = time.time()
    
    for epoch in range(epochs):
        epoch_start = time.time()
        
        # 训练
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        # 评估
        test_loss, test_acc = evaluate(
            model, test_loader, criterion, device
        )
        
        # 记录历史
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)
        
        epoch_time = time.time() - epoch_start
        
        print(f"Epoch {epoch + 1}/{epochs} ({epoch_time:.1f}s)")
        print(f"  训练: Loss={train_loss:.4f}, Acc={train_acc:.2f}%")
        print(f"  测试: Loss={test_loss:.4f}, Acc={test_acc:.2f}%")
        
        # 保存最佳模型
        if test_acc > best_acc:
            best_acc = test_acc
            os.makedirs(save_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(save_dir, 'best_model.pth'))
            print(f"  ✓ 保存最佳模型 (Acc={best_acc:.2f}%)")
    
    total_time = time.time() - start_time
    print("=" * 60)
    print(f"训练完成! 总时间: {total_time:.1f}s")
    print(f"最佳测试准确率: {best_acc:.2f}%")
    
    # 保存最终模型和历史
    torch.save(model.state_dict(), os.path.join(save_dir, 'final_model.pth'))
    
    with open(os.path.join(save_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    
    return history


def plot_history(history: Dict[str, List[float]], save_path: str = None):
    """绘制训练历史
    
    Args:
        history: 训练历史字典
        save_path: 保存路径
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # 损失曲线
    ax1 = axes[0]
    ax1.plot(epochs, history['train_loss'], 'b-', linewidth=2, label='训练损失')
    ax1.plot(epochs, history['test_loss'], 'r-', linewidth=2, label='测试损失')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('损失曲线', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 准确率曲线
    ax2 = axes[1]
    ax2.plot(epochs, history['train_acc'], 'b-', linewidth=2, label='训练准确率')
    ax2.plot(epochs, history['test_acc'], 'r-', linewidth=2, label='测试准确率')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('准确率曲线', fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"图表已保存到: {save_path}")
    
    plt.show()


def main():
    """主函数"""
    # 配置
    config = {
        'model_type': 'mlp',
        'hidden_sizes': [256, 128],
        'dropout': 0.2,
        'batch_size': 64,
        'epochs': 10,
        'learning_rate': 0.001
    }
    
    # 设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 创建结果目录
    os.makedirs('results', exist_ok=True)
    
    print("=" * 60)
    print("MNIST 手写数字分类器训练")
    print("=" * 60)
    print(f"\n配置:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print()
    
    # 加载数据
    print("加载数据...")
    train_loader, test_loader = get_data_loaders(batch_size=config['batch_size'])
    print(f"训练集: {len(train_loader.dataset)} 样本")
    print(f"测试集: {len(test_loader.dataset)} 样本")
    print()
    
    # 创建模型
    model = get_model(
        model_type=config['model_type'],
        hidden_sizes=config['hidden_sizes'],
        dropout=config['dropout']
    )
    
    # 训练
    history = train(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        epochs=config['epochs'],
        learning_rate=config['learning_rate'],
        device=device
    )
    
    # 绘制训练历史
    plot_history(history, save_path='results/training_history.png')
    
    # 保存配置
    with open('results/config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    print("\n所有结果已保存到 results/ 目录")


if __name__ == "__main__":
    main()
