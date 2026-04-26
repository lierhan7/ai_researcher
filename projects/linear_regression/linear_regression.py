"""
线性回归模型实现

从零实现线性回归，包含：
- 前向传播
- 损失计算
- 反向传播（梯度计算）
- 梯度下降优化
"""

import numpy as np
from typing import Tuple, List, Optional


class LinearRegression:
    """线性回归模型
    
    从零实现的线性回归模型，支持多元线性回归。
    
    模型: y = Xw + b
    损失: MSE = (1/n) * sum((y - y_hat)^2)
    
    Attributes:
        n_features: 特征数量
        weights: 权重向量 (n_features,)
        bias: 偏置标量
        history: 训练历史（损失记录）
    """
    
    def __init__(self, n_features: int):
        """初始化线性回归模型
        
        Args:
            n_features: 输入特征的数量
        """
        self.n_features = n_features
        
        # 初始化参数（小随机值）
        self.weights = np.random.randn(n_features) * 0.01
        self.bias = 0.0
        
        # 训练历史
        self.history = {'loss': []}
    
    def forward(self, X: np.ndarray) -> np.ndarray:
        """前向传播
        
        计算 y_hat = X @ w + b
        
        Args:
            X: 输入特征矩阵, shape (n_samples, n_features)
        
        Returns:
            预测值, shape (n_samples,)
        """
        return X @ self.weights + self.bias
    
    def compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """计算均方误差损失
        
        MSE = (1/n) * sum((y_true - y_pred)^2)
        
        Args:
            y_true: 真实值, shape (n_samples,)
            y_pred: 预测值, shape (n_samples,)
        
        Returns:
            MSE 损失值
        """
        n = len(y_true)
        mse = np.sum((y_true - y_pred) ** 2) / n
        return mse
    
    def compute_gradients(
        self, 
        X: np.ndarray, 
        y_true: np.ndarray, 
        y_pred: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """计算梯度
        
        dL/dw = -(2/n) * X^T @ (y - y_hat)
        dL/db = -(2/n) * sum(y - y_hat)
        
        Args:
            X: 输入特征矩阵, shape (n_samples, n_features)
            y_true: 真实值, shape (n_samples,)
            y_pred: 预测值, shape (n_samples,)
        
        Returns:
            (权重梯度, 偏置梯度)
        """
        n = len(y_true)
        error = y_true - y_pred  # (n_samples,)
        
        # 权重梯度: dL/dw = -(2/n) * X^T @ error
        grad_weights = -2 / n * (X.T @ error)
        
        # 偏置梯度: dL/db = -(2/n) * sum(error)
        grad_bias = -2 / n * np.sum(error)
        
        return grad_weights, grad_bias
    
    def update_parameters(
        self, 
        grad_weights: np.ndarray, 
        grad_bias: float, 
        learning_rate: float
    ) -> None:
        """更新参数
        
        w = w - lr * dL/dw
        b = b - lr * dL/db
        
        Args:
            grad_weights: 权重梯度
            grad_bias: 偏置梯度
            learning_rate: 学习率
        """
        self.weights = self.weights - learning_rate * grad_weights
        self.bias = self.bias - learning_rate * grad_bias
    
    def fit(
        self, 
        X: np.ndarray, 
        y: np.ndarray, 
        epochs: int = 1000,
        learning_rate: float = 0.01,
        verbose: bool = True,
        print_every: int = 100
    ) -> 'LinearRegression':
        """训练模型
        
        Args:
            X: 训练数据特征, shape (n_samples, n_features)
            y: 训练数据标签, shape (n_samples,)
            epochs: 训练轮数
            learning_rate: 学习率
            verbose: 是否打印训练信息
            print_every: 每隔多少轮打印一次
        
        Returns:
            self（支持链式调用）
        """
        self.history = {'loss': []}
        
        for epoch in range(epochs):
            # 1. 前向传播
            y_pred = self.forward(X)
            
            # 2. 计算损失
            loss = self.compute_loss(y, y_pred)
            self.history['loss'].append(loss)
            
            # 3. 计算梯度
            grad_w, grad_b = self.compute_gradients(X, y, y_pred)
            
            # 4. 更新参数
            self.update_parameters(grad_w, grad_b, learning_rate)
            
            # 打印训练信息
            if verbose and (epoch + 1) % print_every == 0:
                print(f"Epoch {epoch + 1}/{epochs}, Loss: {loss:.6f}")
        
        if verbose:
            print(f"\n训练完成！最终损失: {self.history['loss'][-1]:.6f}")
            print(f"学习到的参数:")
            print(f"  权重: {self.weights}")
            print(f"  偏置: {self.bias:.4f}")
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测
        
        Args:
            X: 输入特征矩阵, shape (n_samples, n_features)
        
        Returns:
            预测值, shape (n_samples,)
        """
        return self.forward(X)
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """计算 R² 分数
        
        R² = 1 - SS_res / SS_tot
        
        Args:
            X: 特征矩阵
            y: 真实值
        
        Returns:
            R² 分数 (0 到 1，越高越好)
        """
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        
        return 1 - ss_res / ss_tot


class LinearRegressionWithRegularization(LinearRegression):
    """带正则化的线性回归
    
    支持 L1 (Lasso) 和 L2 (Ridge) 正则化。
    
    损失函数:
    - L2: MSE + lambda * ||w||^2
    - L1: MSE + lambda * ||w||_1
    """
    
    def __init__(self, n_features: int, reg_type: str = 'l2', reg_lambda: float = 0.01):
        """初始化
        
        Args:
            n_features: 特征数量
            reg_type: 正则化类型 ('l1', 'l2', 'none')
            reg_lambda: 正则化系数
        """
        super().__init__(n_features)
        self.reg_type = reg_type
        self.reg_lambda = reg_lambda
    
    def compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """计算带正则化的损失"""
        mse = super().compute_loss(y_true, y_pred)
        
        if self.reg_type == 'l2':
            reg = self.reg_lambda * np.sum(self.weights ** 2)
        elif self.reg_type == 'l1':
            reg = self.reg_lambda * np.sum(np.abs(self.weights))
        else:
            reg = 0
        
        return mse + reg
    
    def compute_gradients(
        self, 
        X: np.ndarray, 
        y_true: np.ndarray, 
        y_pred: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """计算带正则化项的梯度"""
        grad_w, grad_b = super().compute_gradients(X, y_true, y_pred)
        
        if self.reg_type == 'l2':
            grad_w += 2 * self.reg_lambda * self.weights
        elif self.reg_type == 'l1':
            grad_w += self.reg_lambda * np.sign(self.weights)
        
        return grad_w, grad_b


# ============================================
# 工具函数
# ============================================

def generate_linear_data(
    n_samples: int = 100,
    n_features: int = 1,
    noise: float = 0.1,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """生成线性回归数据
    
    Args:
        n_samples: 样本数量
        n_features: 特征数量
        noise: 噪声标准差
        random_state: 随机种子
    
    Returns:
        (X, y, true_weights, true_bias)
    """
    np.random.seed(random_state)
    
    # 生成真实参数
    true_weights = np.random.randn(n_features) * 2
    true_bias = np.random.randn() * 2
    
    # 生成特征
    X = np.random.randn(n_samples, n_features)
    
    # 生成标签 (加噪声)
    y = X @ true_weights + true_bias + np.random.randn(n_samples) * noise
    
    return X, y, true_weights, true_bias


def train_test_split(
    X: np.ndarray, 
    y: np.ndarray, 
    test_ratio: float = 0.2,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """划分训练集和测试集
    
    Args:
        X: 特征矩阵
        y: 标签
        test_ratio: 测试集比例
        random_state: 随机种子
    
    Returns:
        (X_train, X_test, y_train, y_test)
    """
    np.random.seed(random_state)
    
    n_samples = len(y)
    n_test = int(n_samples * test_ratio)
    
    indices = np.random.permutation(n_samples)
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]
    
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


if __name__ == "__main__":
    # 简单测试
    print("=== 线性回归模型测试 ===\n")
    
    # 生成数据
    X, y, true_w, true_b = generate_linear_data(
        n_samples=100, 
        n_features=2, 
        noise=0.1
    )
    print(f"真实参数: weights={true_w}, bias={true_b:.4f}\n")
    
    # 划分数据
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    
    # 创建并训练模型
    model = LinearRegression(n_features=2)
    model.fit(X_train, y_train, epochs=1000, learning_rate=0.1)
    
    # 评估
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    
    print(f"\n训练集 R²: {train_score:.4f}")
    print(f"测试集 R²: {test_score:.4f}")
