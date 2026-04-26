"""
MNIST 分类器模型

从零实现多层感知机 (MLP) 用于手写数字识别。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional


class MLP(nn.Module):
    """多层感知机
    
    一个简单的全连接神经网络，用于 MNIST 手写数字分类。
    
    结构: 输入(784) → 隐藏层1 → 隐藏层2 → ... → 输出(10)
    
    Attributes:
        layers: 网络层列表
        dropout: Dropout 层
    """
    
    def __init__(
        self,
        input_size: int = 784,
        hidden_sizes: List[int] = [256, 128],
        output_size: int = 10,
        dropout: float = 0.2
    ):
        """初始化 MLP
        
        Args:
            input_size: 输入维度 (28*28=784)
            hidden_sizes: 隐藏层大小列表
            output_size: 输出维度 (10 个类别)
            dropout: Dropout 概率
        """
        super().__init__()
        
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size
        
        # 构建网络层
        layers = []
        in_features = input_size
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(in_features, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_features = hidden_size
        
        # 输出层 (不加激活函数，后面用 CrossEntropyLoss)
        layers.append(nn.Linear(in_features, output_size))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播
        
        Args:
            x: 输入图像, shape (batch_size, 1, 28, 28) 或 (batch_size, 784)
        
        Returns:
            logits, shape (batch_size, 10)
        """
        # 展平图像
        if x.dim() == 4:
            x = x.view(x.size(0), -1)
        elif x.dim() == 3:
            x = x.view(x.size(0), -1)
        
        return self.network(x)
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """预测类别
        
        Args:
            x: 输入图像
        
        Returns:
            预测的类别索引
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            return torch.argmax(logits, dim=1)
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """预测概率分布
        
        Args:
            x: 输入图像
        
        Returns:
            每个类别的概率
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            return F.softmax(logits, dim=1)
    
    def count_parameters(self) -> int:
        """统计可训练参数数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class MLPWithBatchNorm(nn.Module):
    """带批归一化的 MLP
    
    在每个线性层后添加 BatchNorm，可以加速训练。
    """
    
    def __init__(
        self,
        input_size: int = 784,
        hidden_sizes: List[int] = [256, 128],
        output_size: int = 10,
        dropout: float = 0.2
    ):
        super().__init__()
        
        layers = []
        in_features = input_size
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(in_features, hidden_size))
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_features = hidden_size
        
        layers.append(nn.Linear(in_features, output_size))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() >= 3:
            x = x.view(x.size(0), -1)
        return self.network(x)
    
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class SimpleCNN(nn.Module):
    """简单的卷积神经网络
    
    作为拓展练习，使用 CNN 可以获得更好的效果。
    
    结构:
    Conv1(1→16) → ReLU → MaxPool →
    Conv2(16→32) → ReLU → MaxPool →
    Flatten → FC1(32*7*7→128) → ReLU → FC2(128→10)
    """
    
    def __init__(self, dropout: float = 0.2):
        super().__init__()
        
        # 卷积层
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        
        # 池化层
        self.pool = nn.MaxPool2d(2, 2)
        
        # 全连接层
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 确保输入是 4D: (batch, channel, height, width)
        if x.dim() == 3:
            x = x.unsqueeze(1)
        elif x.dim() == 2:
            x = x.view(-1, 1, 28, 28)
        
        # 卷积层
        x = self.pool(F.relu(self.conv1(x)))  # (batch, 16, 14, 14)
        x = self.pool(F.relu(self.conv2(x)))  # (batch, 32, 7, 7)
        
        # 展平
        x = x.view(x.size(0), -1)  # (batch, 32*7*7)
        
        # 全连接层
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        
        return x
    
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def get_model(
    model_type: str = 'mlp',
    **kwargs
) -> nn.Module:
    """获取模型
    
    Args:
        model_type: 模型类型 ('mlp', 'mlp_bn', 'cnn')
        **kwargs: 模型参数
    
    Returns:
        PyTorch 模型
    """
    models = {
        'mlp': MLP,
        'mlp_bn': MLPWithBatchNorm,
        'cnn': SimpleCNN
    }
    
    if model_type not in models:
        raise ValueError(f"未知模型类型: {model_type}，可选: {list(models.keys())}")
    
    return models[model_type](**kwargs)


if __name__ == "__main__":
    # 测试模型
    print("=== 模型测试 ===\n")
    
    # 创建模型
    model = MLP(hidden_sizes=[256, 128])
    print(f"MLP 模型:")
    print(f"  参数数量: {model.count_parameters():,}")
    print(model)
    
    # 测试前向传播
    x = torch.randn(32, 1, 28, 28)  # batch of 32 images
    y = model(x)
    print(f"\n输入形状: {x.shape}")
    print(f"输出形状: {y.shape}")
    
    # 测试预测
    preds = model.predict(x)
    print(f"预测类别: {preds[:5]}")
    
    # 测试 CNN
    print("\n" + "=" * 40)
    cnn = SimpleCNN()
    print(f"\nCNN 模型:")
    print(f"  参数数量: {cnn.count_parameters():,}")
    y_cnn = cnn(x)
    print(f"CNN 输出形状: {y_cnn.shape}")
