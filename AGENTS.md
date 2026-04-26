# AGENTS.md - AI 初学者教程项目代码规范

> 本文档为 AI 代理提供项目结构、代码规范和工作流程指南

---

## 📋 项目概述

这是一个 AI/深度学习教学项目,包含:
- **教学模块**: 01_math_fundamentals、02_pytorch_fundamentals、03_neuron_from_scratch、04_neural_networks、05_transformer
- **实战项目**: projects/linear_regression、projects/mnist_classifier、projects/tiny_gpt
- **文件类型**: Jupyter Notebooks (.ipynb) 和 Python 脚本 (.py)

---

## 🛠️ 环境配置与依赖

### 创建虚拟环境
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
.\venv\Scripts\activate   # Windows
```

### 安装核心依赖
```bash
pip install torch numpy matplotlib jupyter
```

### 开发依赖(可选)
```bash
pip install pytest pytest-cov black flake8 mypy ipython
```

---

## 🧪 测试与质量检查

### 运行测试
目前项目无测试套件。如果添加测试:
```bash
# 安装测试工具
pip install pytest

# 运行所有测试
pytest

# 运行单个测试文件
pytest tests/test_specific.py

# 运行单个测试函数
pytest tests/test_specific.py::test_function_name

# 带覆盖率报告
pytest --cov=. --cov-report=html
```

### Linting 与格式化
```bash
# 代码格式化(推荐使用 black)
black .

# 代码风格检查
flake8 .

# 类型检查
mypy --ignore-missing-imports .
```

---

## 📝 代码风格规范

### 通用原则
- **语言**: 代码注释和文档字符串使用简体中文
- **缩进**: 2 空格(保持与现有 Python 项目一致)
- **行长度**: 最大 100 字符
- **编码**: UTF-8

### 命名约定

| 类型 | 风格 | 示例 |
|------|------|------|
| 变量名 | snake_case | `learning_rate`, `batch_size` |
| 函数名 | snake_case,动词开头 | `calculate_loss()`, `train_model()` |
| 类名 | PascalCase | `NeuralNetwork`, `TransformerBlock` |
| 常量 | UPPER_SNAKE_CASE | `MAX_EPOCHS`, `DEFAULT_LR` |
| 私有变量/方法 | 前缀单下划线 | `_hidden_state`, `_compute_gradient()` |
| 模块级私有 | 前缀双下划线 | `__internal_config` |

### 导入风格

```python
# 标准库导入
import os
import sys
from typing import List, Dict, Optional

# 第三方库导入
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# 本地导入(教学项目中较少使用)
# 优先使用绝对导入,避免相对导入
```

**导入顺序**:
1. 标准库
2. 第三方库
3. 本地模块
4. 每组之间空一行

### 类型注解

**强烈推荐**在所有函数中使用类型注解:

```python
def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str = "cpu"
) -> float:
    """训练一个 epoch
    
    Args:
        model: PyTorch 模型
        dataloader: 数据加载器
        optimizer: 优化器
        device: 计算设备,默认 "cpu"
    
    Returns:
        平均损失值
    """
    total_loss = 0.0
    # 实现代码...
    return total_loss / len(dataloader)
```

**注意事项**:
- 使用 `from __future__ import annotations` 支持延迟类型评估
- 对于复杂类型,使用 `typing` 模块: `List`, `Dict`, `Optional`, `Union`, `Tuple`
- NumPy 数组使用 `np.ndarray`,不需要详细标注 shape
- PyTorch 张量使用 `torch.Tensor`

### 文档字符串风格

**模块级文档**:
```python
"""
模块简介: 实现基础神经元的前向和反向传播

本模块包含:
- Neuron 类: 单个神经元的完整实现
- 激活函数: sigmoid, relu, tanh
- 损失函数: MSE, CrossEntropy
"""
```

**函数文档**(Google 风格):
```python
def forward_pass(x: np.ndarray, weights: np.ndarray, bias: float) -> np.ndarray:
    """执行神经元的前向传播
    
    计算 z = wx + b,其中 w 是权重,x 是输入,b 是偏置
    
    Args:
        x: 输入特征,shape 为 (batch_size, n_features)
        weights: 权重向量,shape 为 (n_features,)
        bias: 偏置标量
    
    Returns:
        线性输出 z,shape 为 (batch_size,)
    
    示例:
        >>> x = np.array([[1.0, 2.0], [3.0, 4.0]])
        >>> w = np.array([0.5, 0.3])
        >>> b = 0.1
        >>> forward_pass(x, w, b)
        array([1.2, 2.8])
    """
    return np.dot(x, weights) + bias
```

**类文档**:
```python
class SimpleNeuron:
    """简单神经元实现
    
    这是一个单层感知机,包含:
    - 可训练的权重和偏置
    - 前向传播方法
    - 反向传播方法
    
    Attributes:
        weights: 权重向量
        bias: 偏置标量
        learning_rate: 学习率
    """
    
    def __init__(self, input_size: int, learning_rate: float = 0.01):
        """初始化神经元
        
        Args:
            input_size: 输入特征维度
            learning_rate: 学习率,默认 0.01
        """
        self.weights = np.random.randn(input_size)
        self.bias = 0.0
        self.learning_rate = learning_rate
```

### 错误处理

**使用具体的异常类型**:
```python
# 好的做法
def load_dataset(path: str) -> np.ndarray:
    """加载数据集"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"数据集文件不存在: {path}")
    
    data = np.load(path)
    if data.shape[0] == 0:
        raise ValueError("数据集为空,请检查文件内容")
    
    return data

# 避免
try:
    data = load_dataset("data.npy")
except Exception:  # 太宽泛
    pass  # 空的 except 块
```

**自定义异常**(如果需要):
```python
class TrainingError(Exception):
    """训练过程中发生的错误"""
    pass

class ModelConvergenceError(TrainingError):
    """模型未收敛"""
    pass
```

---

## 📓 Jupyter Notebook 规范

### Cell 组织结构

```python
# Cell 1: 标题和说明
"""
# 01 - 函数与导数基础

学习目标:
- 理解导数的定义
- 实现数值求导
- 可视化函数及其导数
"""

# Cell 2: 导入依赖
import numpy as np
import matplotlib.pyplot as plt
from typing import Callable

# Cell 3: 配置可视化
plt.rcParams['font.sans-serif'] = ['SimHei']  # 支持中文显示
plt.rcParams['axes.unicode_minus'] = False

# Cell 4-N: 实现与演示
# 每个 cell 聚焦一个小概念
```

### Notebook 命名
- 使用数字前缀排序: `01_topic.ipynb`, `02_topic.ipynb`
- 文件名用下划线分隔: `03_gradient_descent.ipynb`
- 保持与 README 中的描述一致

### 输出管理
- **清除无关输出**: 提交前清除调试输出
- **保留关键可视化**: 图表和关键结果应保留
- **避免过大输出**: 限制打印的数组大小

```python
# 好的做法
print(f"训练损失: {loss:.4f}")
print(f"准确率: {accuracy:.2%}")

# 避免
print(huge_array)  # 输出几千行
```

---

## 🏗️ 项目结构约定

### 模块目录结构
```
01_math_fundamentals/
├── 01_functions_derivatives.ipynb
├── 02_vectors_matrices_norms.ipynb
├── ...
└── utils.py  # 如果需要共享工具函数
```

### 项目目录结构
```
projects/linear_regression/
├── README.md              # 项目说明
├── linear_regression.py   # 主实现
├── train.py              # 训练脚本
├── test.py               # 测试脚本
├── data/                 # 数据目录
│   └── dataset.csv
└── results/              # 结果输出
    ├── model.pt
    └── metrics.json
```

---

## 🔄 Git 工作流程

### 提交规范

**提交消息格式**:
```
<type>(<scope>): <subject>

<body>
```

**Type 类型**:
- `feat`: 新增教学内容或功能
- `fix`: 修复错误
- `docs`: 文档更新
- `refactor`: 代码重构
- `style`: 格式调整
- `test`: 测试相关
- `chore`: 构建/工具配置

**示例**:
```bash
git commit -m "feat(transformer): 添加多头注意力机制实现"
git commit -m "fix(neuron): 修正反向传播梯度计算错误"
git commit -m "docs(readme): 更新环境配置说明"
```

### 分支策略
- `main`: 稳定版本
- `dev`: 开发分支
- `feature/xxx`: 新功能分支
- `fix/xxx`: 修复分支

---

## 🎯 AI 代理工作指南

### 创建新教学内容时
1. **阅读同类 notebook**: 先查看同模块已有的教学文件,保持风格一致
2. **遵循命名规范**: 使用数字前缀和描述性名称
3. **添加中文注释**: 所有代码都要有清晰的中文说明
4. **包含示例和可视化**: 教学内容要直观易懂

### 修改现有代码时
1. **保持向后兼容**: 不破坏已有的教学示例
2. **更新文档**: 如果接口变化,同步更新 README 和注释
3. **验证可运行性**: 确保 notebook 能从头到尾执行

### 添加新项目时
1. **创建完整目录结构**: 包含 README、代码、数据、结果目录
2. **提供运行说明**: 在 README 中说明如何训练和测试
3. **添加到主 README**: 更新项目列表

---

## ⚠️ 常见陷阱与最佳实践

### NumPy 与 PyTorch 互操作
```python
# Tensor -> NumPy
tensor = torch.randn(3, 4)
array = tensor.numpy()  # 共享内存
array = tensor.detach().cpu().numpy()  # 安全方式(梯度/GPU)

# NumPy -> Tensor
array = np.random.randn(3, 4)
tensor = torch.from_numpy(array)  # 共享内存
tensor = torch.tensor(array)  # 复制数据
```

### 随机种子设置
```python
def set_seed(seed: int = 42):
    """设置随机种子以保证可复现性"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
```

### 设备管理
```python
# 自动选择设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 模型和数据都要移到设备
model = model.to(device)
inputs = inputs.to(device)
```

### 内存管理
```python
# 清理不需要的张量
del large_tensor
torch.cuda.empty_cache()  # 如果使用 GPU

# 使用 with torch.no_grad() 进行推理
with torch.no_grad():
    output = model(input)
```

---

## 📚 推荐工具

- **编辑器**: VSCode + Python 插件 + Jupyter 插件
- **格式化**: Black (自动格式化)
- **Linting**: Flake8 或 Ruff
- **类型检查**: MyPy
- **版本控制**: Git + GitHub

---

**最后更新**: 2026-02-01
**维护者**: AI Researcher Project
