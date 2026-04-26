"""
线性回归项目工具函数

包含数据生成、可视化、评估等辅助函数。
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional


# ============================================
# 数据生成
# ============================================

def generate_1d_data(
    n_samples: int = 100,
    weight: float = 2.0,
    bias: float = 1.0,
    noise: float = 0.5,
    x_range: Tuple[float, float] = (-3, 3),
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """生成一维线性数据
    
    y = weight * x + bias + noise
    
    Args:
        n_samples: 样本数量
        weight: 真实权重
        bias: 真实偏置
        noise: 噪声标准差
        x_range: x 的取值范围
        random_state: 随机种子
    
    Returns:
        (X, y)
    """
    np.random.seed(random_state)
    
    X = np.random.uniform(x_range[0], x_range[1], (n_samples, 1))
    y = weight * X.squeeze() + bias + np.random.randn(n_samples) * noise
    
    return X, y


def generate_polynomial_data(
    n_samples: int = 100,
    coefficients: List[float] = [1, 2, 1],  # [a0, a1, a2, ...] for a0 + a1*x + a2*x^2 + ...
    noise: float = 0.5,
    x_range: Tuple[float, float] = (-3, 3),
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """生成多项式数据
    
    Args:
        n_samples: 样本数量
        coefficients: 多项式系数 [a0, a1, a2, ...]
        noise: 噪声标准差
        x_range: x 的取值范围
        random_state: 随机种子
    
    Returns:
        (X, y)
    """
    np.random.seed(random_state)
    
    X = np.random.uniform(x_range[0], x_range[1], (n_samples, 1))
    x = X.squeeze()
    
    y = np.zeros(n_samples)
    for i, coef in enumerate(coefficients):
        y += coef * (x ** i)
    
    y += np.random.randn(n_samples) * noise
    
    return X, y


def create_polynomial_features(X: np.ndarray, degree: int) -> np.ndarray:
    """创建多项式特征
    
    将一维特征扩展为多项式特征 [1, x, x^2, ..., x^degree]
    
    Args:
        X: 原始特征, shape (n_samples, 1)
        degree: 多项式阶数
    
    Returns:
        多项式特征矩阵, shape (n_samples, degree + 1)
    """
    x = X.squeeze()
    features = np.column_stack([x ** i for i in range(degree + 1)])
    return features


# ============================================
# 可视化
# ============================================

def plot_data_and_fit(
    X: np.ndarray,
    y: np.ndarray,
    model=None,
    title: str = "线性回归拟合结果",
    xlabel: str = "X",
    ylabel: str = "y",
    figsize: Tuple[int, int] = (10, 6)
) -> None:
    """绘制数据点和拟合直线
    
    Args:
        X: 特征矩阵 (一维情况)
        y: 标签
        model: 训练好的模型 (需要有 predict 方法)
        title: 图表标题
        xlabel: x 轴标签
        ylabel: y 轴标签
        figsize: 图表大小
    """
    plt.figure(figsize=figsize)
    
    # 绘制数据点
    x_plot = X.squeeze() if X.ndim > 1 else X
    plt.scatter(x_plot, y, alpha=0.6, label='数据点', c='blue', edgecolors='white')
    
    # 绘制拟合直线
    if model is not None:
        x_line = np.linspace(x_plot.min(), x_plot.max(), 100).reshape(-1, 1)
        y_line = model.predict(x_line)
        plt.plot(x_line, y_line, 'r-', linewidth=2, label='拟合直线')
    
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_training_history(
    history: dict,
    title: str = "训练损失曲线",
    figsize: Tuple[int, int] = (10, 6)
) -> None:
    """绘制训练历史
    
    Args:
        history: 训练历史字典 {'loss': [...]}
        title: 图表标题
        figsize: 图表大小
    """
    plt.figure(figsize=figsize)
    
    plt.plot(history['loss'], 'b-', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(True, alpha=0.3)
    
    # 标注最终损失
    final_loss = history['loss'][-1]
    plt.axhline(y=final_loss, color='r', linestyle='--', alpha=0.5)
    plt.annotate(f'最终损失: {final_loss:.6f}', 
                 xy=(len(history['loss']) - 1, final_loss),
                 xytext=(len(history['loss']) * 0.7, final_loss * 1.5),
                 arrowprops=dict(arrowstyle='->', color='gray'),
                 fontsize=10)
    
    plt.tight_layout()
    plt.show()


def plot_gradient_descent_path(
    X: np.ndarray,
    y: np.ndarray,
    weight_history: List[float],
    bias_history: List[float],
    w_range: Tuple[float, float] = (-1, 5),
    b_range: Tuple[float, float] = (-1, 5),
    title: str = "梯度下降路径",
    figsize: Tuple[int, int] = (10, 8)
) -> None:
    """绘制梯度下降在损失曲面上的路径（仅适用于一维特征）
    
    Args:
        X: 特征矩阵, shape (n_samples, 1)
        y: 标签
        weight_history: 权重历史
        bias_history: 偏置历史
        w_range: 权重范围
        b_range: 偏置范围
        title: 图表标题
        figsize: 图表大小
    """
    x = X.squeeze()
    n = len(y)
    
    # 创建网格
    w_vals = np.linspace(w_range[0], w_range[1], 100)
    b_vals = np.linspace(b_range[0], b_range[1], 100)
    W, B = np.meshgrid(w_vals, b_vals)
    
    # 计算损失曲面
    Z = np.zeros_like(W)
    for i in range(W.shape[0]):
        for j in range(W.shape[1]):
            y_pred = x * W[i, j] + B[i, j]
            Z[i, j] = np.mean((y - y_pred) ** 2)
    
    # 绘制
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # 等高线图
    ax1 = axes[0]
    contour = ax1.contour(W, B, Z, levels=30, cmap='viridis')
    ax1.clabel(contour, inline=True, fontsize=8)
    ax1.plot(weight_history, bias_history, 'r.-', markersize=5, linewidth=1)
    ax1.plot(weight_history[0], bias_history[0], 'go', markersize=10, label='起点')
    ax1.plot(weight_history[-1], bias_history[-1], 'r*', markersize=15, label='终点')
    ax1.set_xlabel('权重 w', fontsize=12)
    ax1.set_ylabel('偏置 b', fontsize=12)
    ax1.set_title('损失函数等高线与梯度下降路径', fontsize=12)
    ax1.legend()
    
    # 3D 曲面图
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.plot_surface(W, B, Z, cmap='viridis', alpha=0.8, edgecolor='none')
    
    # 计算路径上的损失
    path_losses = []
    for w, b in zip(weight_history, bias_history):
        y_pred = x * w + b
        loss = np.mean((y - y_pred) ** 2)
        path_losses.append(loss)
    
    ax2.plot(weight_history, bias_history, path_losses, 'r.-', markersize=5, linewidth=2)
    ax2.set_xlabel('权重 w', fontsize=10)
    ax2.set_ylabel('偏置 b', fontsize=10)
    ax2.set_zlabel('损失', fontsize=10)
    ax2.set_title('损失曲面与梯度下降路径', fontsize=12)
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.show()


def plot_prediction_comparison(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "预测值 vs 真实值",
    figsize: Tuple[int, int] = (10, 5)
) -> None:
    """绘制预测值与真实值的对比
    
    Args:
        y_true: 真实值
        y_pred: 预测值
        title: 图表标题
        figsize: 图表大小
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # 散点图
    ax1 = axes[0]
    ax1.scatter(y_true, y_pred, alpha=0.6, edgecolors='white')
    
    # 对角线
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax1.plot(lims, lims, 'r--', linewidth=2, label='理想拟合')
    
    ax1.set_xlabel('真实值', fontsize=12)
    ax1.set_ylabel('预测值', fontsize=12)
    ax1.set_title('预测值 vs 真实值', fontsize=12)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 残差图
    ax2 = axes[1]
    residuals = y_true - y_pred
    ax2.scatter(y_pred, residuals, alpha=0.6, edgecolors='white')
    ax2.axhline(y=0, color='r', linestyle='--', linewidth=2)
    ax2.set_xlabel('预测值', fontsize=12)
    ax2.set_ylabel('残差 (真实值 - 预测值)', fontsize=12)
    ax2.set_title('残差分布', fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.show()


# ============================================
# 评估指标
# ============================================

def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算 MSE"""
    return np.mean((y_true - y_pred) ** 2)


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算 RMSE"""
    return np.sqrt(mean_squared_error(y_true, y_pred))


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算 MAE"""
    return np.mean(np.abs(y_true - y_pred))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算 R² 分数"""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot


def evaluate_model(
    model,
    X: np.ndarray,
    y: np.ndarray,
    dataset_name: str = "测试集"
) -> dict:
    """评估模型性能
    
    Args:
        model: 模型 (需要有 predict 方法)
        X: 特征
        y: 标签
        dataset_name: 数据集名称
    
    Returns:
        评估指标字典
    """
    y_pred = model.predict(X)
    
    metrics = {
        'MSE': mean_squared_error(y, y_pred),
        'RMSE': root_mean_squared_error(y, y_pred),
        'MAE': mean_absolute_error(y, y_pred),
        'R²': r2_score(y, y_pred)
    }
    
    print(f"=== {dataset_name}评估结果 ===")
    for name, value in metrics.items():
        print(f"{name}: {value:.6f}")
    
    return metrics


# ============================================
# 数据预处理
# ============================================

def normalize(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """标准化特征 (Z-score normalization)
    
    X_norm = (X - mean) / std
    
    Args:
        X: 特征矩阵
    
    Returns:
        (标准化后的 X, 均值, 标准差)
    """
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std[std == 0] = 1  # 避免除零
    X_norm = (X - mean) / std
    return X_norm, mean, std


def min_max_scale(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Min-Max 缩放到 [0, 1]
    
    Args:
        X: 特征矩阵
    
    Returns:
        (缩放后的 X, 最小值, 最大值)
    """
    min_val = np.min(X, axis=0)
    max_val = np.max(X, axis=0)
    range_val = max_val - min_val
    range_val[range_val == 0] = 1  # 避免除零
    X_scaled = (X - min_val) / range_val
    return X_scaled, min_val, max_val


if __name__ == "__main__":
    # 测试工具函数
    print("=== 工具函数测试 ===\n")
    
    # 生成数据
    X, y = generate_1d_data(n_samples=50, weight=2.5, bias=1.0, noise=0.3)
    print(f"生成数据: X.shape={X.shape}, y.shape={y.shape}")
    
    # 多项式特征
    X_poly = create_polynomial_features(X, degree=3)
    print(f"多项式特征: X_poly.shape={X_poly.shape}")
    
    # 评估指标
    y_pred = 2.5 * X.squeeze() + 1.0  # 理想预测
    print(f"\nMSE: {mean_squared_error(y, y_pred):.6f}")
    print(f"RMSE: {root_mean_squared_error(y, y_pred):.6f}")
    print(f"MAE: {mean_absolute_error(y, y_pred):.6f}")
    print(f"R²: {r2_score(y, y_pred):.6f}")
