# 📈 Linear Regression 项目

> 手写线性回归，巩固数学基础

---

## 📋 项目概述

这是课程的第一个里程碑项目。通过从零实现线性回归，你将巩固以下知识：

- **数学基础**：梯度、链式法则、矩阵运算
- **优化算法**：梯度下降
- **机器学习基础**：损失函数、模型训练

---

## 🎯 学习目标

1. 理解线性回归的数学原理
2. 手动实现前向传播和反向传播
3. 实现梯度下降优化算法
4. 可视化训练过程和结果
5. 与 PyTorch 实现对比验证

---

## 📁 项目结构

```
linear_regression/
├── README.md              # 项目说明（本文件）
├── linear_regression.py   # 线性回归模型实现
├── train.py              # 训练脚本
├── utils.py              # 工具函数
└── demo.ipynb            # 交互式演示
```

---

## 🚀 快速开始

### 1. 运行演示

```bash
# 在项目目录下
cd projects/linear_regression

# 运行训练脚本
python train.py

# 或打开 Jupyter Notebook
jupyter notebook demo.ipynb
```

### 2. 使用模型

```python
from linear_regression import LinearRegression

# 创建模型
model = LinearRegression(n_features=2)

# 训练
model.fit(X_train, y_train, epochs=1000, lr=0.01)

# 预测
predictions = model.predict(X_test)

# 查看参数
print(f"权重: {model.weights}")
print(f"偏置: {model.bias}")
```

---

## 📊 数学原理

### 线性回归模型

$$\hat{y} = Xw + b$$

其中：
- $X$：输入特征矩阵 $(n, m)$，$n$ 个样本，$m$ 个特征
- $w$：权重向量 $(m, 1)$
- $b$：偏置标量
- $\hat{y}$：预测值 $(n, 1)$

### 损失函数（MSE）

$$L = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

### 梯度推导

$$\frac{\partial L}{\partial w} = -\frac{2}{n} X^T (y - \hat{y})$$

$$\frac{\partial L}{\partial b} = -\frac{2}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)$$

### 参数更新

$$w \leftarrow w - \eta \cdot \frac{\partial L}{\partial w}$$

$$b \leftarrow b - \eta \cdot \frac{\partial L}{\partial b}$$

---

## 📈 预期结果

运行 `train.py` 后，你应该看到：

1. **训练曲线**：损失逐渐下降
2. **拟合效果**：预测线与数据点吻合
3. **参数对比**：手写实现与 PyTorch 结果一致

---

## 🎓 扩展练习

1. **添加正则化**：实现 L1/L2 正则化
2. **多项式回归**：添加特征变换
3. **批量梯度下降**：实现 mini-batch SGD
4. **学习率调度**：实现学习率衰减

---

## 📚 相关课程

- [01_math_fundamentals](../../01_math_fundamentals/) - 数学基础
- [03_neuron_from_scratch](../../03_neuron_from_scratch/) - 神经元实现

---

**Happy Coding! 🚀**
