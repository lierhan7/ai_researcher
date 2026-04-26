# ✍️ MNIST 手写数字分类项目

> 使用神经网络实现手写数字识别，掌握深度学习基础

---

## 📚 项目概述

本项目从零实现一个多层感知机 (MLP) 来识别 MNIST 手写数字数据集。通过这个项目，你将：

1. **理解神经网络结构**: 多层全连接网络
2. **掌握训练流程**: 前向传播、损失计算、反向传播、参数更新
3. **学习正则化技术**: Dropout、权重衰减
4. **评估模型性能**: 准确率、混淆矩阵

---

## 📁 项目结构

```
projects/mnist_classifier/
├── README.md              # 项目说明
├── model.py               # 神经网络模型
├── train.py               # 训练脚本
├── evaluate.py            # 评估脚本
├── demo.ipynb             # 交互式演示
└── results/               # 训练结果
    ├── model.pth          # 模型权重
    └── metrics.json       # 评估指标
```

---

## 🧮 核心概念

### 神经网络结构

```
输入层 (784) → 隐藏层1 (256) → 隐藏层2 (128) → 输出层 (10)
     ↓              ↓               ↓              ↓
  图像展平       ReLU激活        ReLU激活       Softmax
```

### 数学公式

**前向传播**:
$$\mathbf{h}_1 = \text{ReLU}(\mathbf{W}_1 \mathbf{x} + \mathbf{b}_1)$$
$$\mathbf{h}_2 = \text{ReLU}(\mathbf{W}_2 \mathbf{h}_1 + \mathbf{b}_2)$$
$$\mathbf{y} = \text{Softmax}(\mathbf{W}_3 \mathbf{h}_2 + \mathbf{b}_3)$$

**交叉熵损失**:
$$\mathcal{L} = -\sum_{c=1}^{10} y_c \log(\hat{y}_c)$$

---

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install torch torchvision numpy matplotlib
```

### 2. 训练模型

```bash
cd projects/mnist_classifier
python train.py
```

### 3. 评估模型

```bash
python evaluate.py
```

### 4. 交互式演示

```bash
jupyter notebook demo.ipynb
```

---

## 📊 预期结果

| 指标 | 数值 |
|------|------|
| 训练准确率 | ~99% |
| 测试准确率 | ~97-98% |
| 训练轮数 | 10 epochs |
| 训练时间 | ~2-5 分钟 |

---

## 🔧 模型配置

```python
# 默认配置
config = {
    'hidden_sizes': [256, 128],   # 隐藏层大小
    'dropout': 0.2,               # Dropout 率
    'learning_rate': 0.001,       # 学习率
    'batch_size': 64,             # 批次大小
    'epochs': 10,                 # 训练轮数
}
```

---

## 📈 拓展练习

1. **调整网络结构**: 增加/减少隐藏层，观察效果
2. **尝试不同优化器**: SGD vs Adam vs RMSprop
3. **添加批归一化**: 加速训练收敛
4. **实现卷积网络**: 升级到 CNN，提高准确率

---

## 📚 相关知识

- 01_math_fundamentals: 数学基础
- 03_neuron_from_scratch: 神经元原理
- 04_neural_networks: 网络架构

---

**Happy Learning! 🎓**
