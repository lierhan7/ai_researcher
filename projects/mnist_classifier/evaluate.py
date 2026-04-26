"""
MNIST 分类器评估脚本

加载训练好的模型并进行详细评估。
"""

import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from typing import Tuple, Dict

from model import MLP, get_model


def load_model(
    model_path: str = 'results/best_model.pth',
    model_type: str = 'mlp',
    **kwargs
) -> nn.Module:
    """加载训练好的模型
    
    Args:
        model_path: 模型权重路径
        model_type: 模型类型
        **kwargs: 模型参数
    
    Returns:
        加载好权重的模型
    """
    model = get_model(model_type, **kwargs)
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    return model


def compute_confusion_matrix(
    model: nn.Module,
    test_loader: DataLoader,
    device: str = 'cpu'
) -> np.ndarray:
    """计算混淆矩阵
    
    Args:
        model: 模型
        test_loader: 测试数据加载器
        device: 设备
    
    Returns:
        混淆矩阵 (10x10)
    """
    model = model.to(device)
    model.eval()
    
    confusion = np.zeros((10, 10), dtype=np.int64)
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            
            for t, p in zip(target.cpu().numpy(), pred.cpu().numpy()):
                confusion[t, p] += 1
    
    return confusion


def plot_confusion_matrix(
    confusion: np.ndarray,
    save_path: str = None
):
    """绘制混淆矩阵
    
    Args:
        confusion: 混淆矩阵
        save_path: 保存路径
    """
    plt.figure(figsize=(10, 8))
    
    # 归一化
    confusion_norm = confusion.astype('float') / confusion.sum(axis=1)[:, np.newaxis]
    
    plt.imshow(confusion_norm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('混淆矩阵', fontsize=14)
    plt.colorbar()
    
    tick_marks = np.arange(10)
    plt.xticks(tick_marks, tick_marks)
    plt.yticks(tick_marks, tick_marks)
    
    # 添加数值标签
    thresh = confusion_norm.max() / 2.
    for i in range(10):
        for j in range(10):
            plt.text(j, i, f'{confusion[i, j]}',
                    ha='center', va='center',
                    color='white' if confusion_norm[i, j] > thresh else 'black',
                    fontsize=8)
    
    plt.xlabel('预测类别', fontsize=12)
    plt.ylabel('真实类别', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"混淆矩阵已保存到: {save_path}")
    
    plt.show()


def plot_sample_predictions(
    model: nn.Module,
    test_loader: DataLoader,
    device: str = 'cpu',
    num_samples: int = 25,
    save_path: str = None
):
    """绘制样本预测结果
    
    Args:
        model: 模型
        test_loader: 测试数据加载器
        device: 设备
        num_samples: 显示样本数
        save_path: 保存路径
    """
    model = model.to(device)
    model.eval()
    
    # 获取一批数据
    data, target = next(iter(test_loader))
    data, target = data[:num_samples], target[:num_samples]
    
    with torch.no_grad():
        output = model(data.to(device))
        pred = output.argmax(dim=1).cpu()
        probs = torch.softmax(output, dim=1).cpu()
    
    # 绘制
    rows = int(np.ceil(np.sqrt(num_samples)))
    cols = int(np.ceil(num_samples / rows))
    
    fig, axes = plt.subplots(rows, cols, figsize=(2 * cols, 2.5 * rows))
    axes = axes.flatten()
    
    for i in range(num_samples):
        ax = axes[i]
        img = data[i].squeeze().numpy()
        
        ax.imshow(img, cmap='gray')
        ax.axis('off')
        
        color = 'green' if pred[i] == target[i] else 'red'
        confidence = probs[i, pred[i]].item() * 100
        
        ax.set_title(f'预测: {pred[i].item()} ({confidence:.1f}%)\n真实: {target[i].item()}',
                    fontsize=9, color=color)
    
    # 隐藏多余的子图
    for i in range(num_samples, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle('样本预测结果 (绿色=正确, 红色=错误)', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"样本预测图已保存到: {save_path}")
    
    plt.show()


def find_misclassified(
    model: nn.Module,
    test_loader: DataLoader,
    device: str = 'cpu',
    num_samples: int = 20
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """找出错误分类的样本
    
    Args:
        model: 模型
        test_loader: 测试数据加载器
        device: 设备
        num_samples: 返回样本数
    
    Returns:
        (错误样本图像, 预测类别, 真实类别)
    """
    model = model.to(device)
    model.eval()
    
    misclassified_images = []
    misclassified_preds = []
    misclassified_targets = []
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            
            # 找出错误分类的样本
            wrong_mask = pred != target
            
            misclassified_images.append(data[wrong_mask].cpu())
            misclassified_preds.append(pred[wrong_mask].cpu())
            misclassified_targets.append(target[wrong_mask].cpu())
            
            if sum(len(m) for m in misclassified_images) >= num_samples:
                break
    
    images = torch.cat(misclassified_images)[:num_samples]
    preds = torch.cat(misclassified_preds)[:num_samples]
    targets = torch.cat(misclassified_targets)[:num_samples]
    
    return images, preds, targets


def plot_misclassified(
    images: torch.Tensor,
    preds: torch.Tensor,
    targets: torch.Tensor,
    save_path: str = None
):
    """绘制错误分类的样本
    
    Args:
        images: 图像张量
        preds: 预测类别
        targets: 真实类别
        save_path: 保存路径
    """
    num_samples = len(images)
    rows = int(np.ceil(np.sqrt(num_samples)))
    cols = int(np.ceil(num_samples / rows))
    
    fig, axes = plt.subplots(rows, cols, figsize=(2 * cols, 2.5 * rows))
    axes = axes.flatten()
    
    for i in range(num_samples):
        ax = axes[i]
        img = images[i].squeeze().numpy()
        
        ax.imshow(img, cmap='gray')
        ax.axis('off')
        ax.set_title(f'预测: {preds[i].item()}\n真实: {targets[i].item()}',
                    fontsize=9, color='red')
    
    for i in range(num_samples, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle('错误分类样本', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"错误分类样本图已保存到: {save_path}")
    
    plt.show()


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: str = 'cpu'
) -> Dict[str, float]:
    """全面评估模型
    
    Args:
        model: 模型
        test_loader: 测试数据加载器
        device: 设备
    
    Returns:
        评估指标字典
    """
    model = model.to(device)
    model.eval()
    
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    
    # 每个类别的统计
    class_correct = [0] * 10
    class_total = [0] * 10
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            
            loss = criterion(output, target)
            total_loss += loss.item()
            
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
            
            # 统计每个类别
            for t, p in zip(target.cpu().numpy(), pred.cpu().numpy()):
                class_total[t] += 1
                if t == p:
                    class_correct[t] += 1
    
    # 计算指标
    metrics = {
        'loss': total_loss / len(test_loader),
        'accuracy': 100.0 * correct / total,
        'total_samples': total,
        'correct_samples': correct
    }
    
    # 每个类别的准确率
    for i in range(10):
        metrics[f'class_{i}_accuracy'] = 100.0 * class_correct[i] / class_total[i] if class_total[i] > 0 else 0
    
    return metrics


def main():
    """主函数"""
    print("=" * 60)
    print("MNIST 分类器评估")
    print("=" * 60)
    
    # 检查模型是否存在
    model_path = 'results/best_model.pth'
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在: {model_path}")
        print("请先运行 train.py 训练模型")
        return
    
    # 加载配置
    config_path = 'results/config.json'
    if os.path.exists(config_path):
        with open(config_path) as f:
            config = json.load(f)
    else:
        config = {'hidden_sizes': [256, 128], 'dropout': 0.2}
    
    # 设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"设备: {device}")
    
    # 加载数据
    print("\n加载测试数据...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    test_dataset = datasets.MNIST(
        root='./data',
        train=False,
        transform=transform
    )
    
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    print(f"测试集: {len(test_dataset)} 样本")
    
    # 加载模型
    print("\n加载模型...")
    model = load_model(
        model_path=model_path,
        hidden_sizes=config.get('hidden_sizes', [256, 128]),
        dropout=config.get('dropout', 0.2)
    )
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 评估
    print("\n评估模型...")
    metrics = evaluate_model(model, test_loader, device)
    
    print(f"\n总体指标:")
    print(f"  损失: {metrics['loss']:.4f}")
    print(f"  准确率: {metrics['accuracy']:.2f}%")
    print(f"  正确/总数: {metrics['correct_samples']}/{metrics['total_samples']}")
    
    print(f"\n每个类别的准确率:")
    for i in range(10):
        acc = metrics[f'class_{i}_accuracy']
        bar = '█' * int(acc / 5) + '░' * (20 - int(acc / 5))
        print(f"  类别 {i}: {bar} {acc:.1f}%")
    
    # 保存评估结果
    with open('results/evaluation_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    print("\n评估结果已保存到 results/evaluation_metrics.json")
    
    # 计算并绘制混淆矩阵
    print("\n计算混淆矩阵...")
    confusion = compute_confusion_matrix(model, test_loader, device)
    plot_confusion_matrix(confusion, save_path='results/confusion_matrix.png')
    
    # 绘制样本预测
    print("\n绘制样本预测...")
    plot_sample_predictions(model, test_loader, device, save_path='results/sample_predictions.png')
    
    # 找出并绘制错误分类样本
    print("\n分析错误分类样本...")
    images, preds, targets = find_misclassified(model, test_loader, device)
    plot_misclassified(images, preds, targets, save_path='results/misclassified.png')
    
    print("\n评估完成!")


if __name__ == "__main__":
    main()
