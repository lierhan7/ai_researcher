"""
线性回归训练脚本

演示完整的训练流程，包括：
- 数据生成与可视化
- 模型训练与监控
- 梯度下降路径可视化
- 模型评估
"""

import numpy as np
import matplotlib.pyplot as plt
from linear_regression import LinearRegression, generate_linear_data, train_test_split
from utils import (
    generate_1d_data,
    plot_data_and_fit,
    plot_training_history,
    plot_gradient_descent_path,
    plot_prediction_comparison,
    evaluate_model
)


def demo_1d_linear_regression():
    """一维线性回归演示"""
    print("=" * 60)
    print("一维线性回归演示")
    print("=" * 60)
    
    # 1. 生成数据
    print("\n1. 生成数据...")
    true_weight = 2.5
    true_bias = 1.0
    X, y = generate_1d_data(
        n_samples=100,
        weight=true_weight,
        bias=true_bias,
        noise=0.5,
        random_state=42
    )
    print(f"   真实参数: weight={true_weight}, bias={true_bias}")
    print(f"   数据形状: X.shape={X.shape}, y.shape={y.shape}")
    
    # 2. 可视化原始数据
    print("\n2. 可视化原始数据...")
    plt.figure(figsize=(8, 5))
    plt.scatter(X.squeeze(), y, alpha=0.6, edgecolors='white')
    plt.xlabel('X', fontsize=12)
    plt.ylabel('y', fontsize=12)
    plt.title('原始数据分布', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/data_distribution.png', dpi=100)
    plt.show()
    
    # 3. 创建并训练模型
    print("\n3. 训练线性回归模型...")
    model = LinearRegression(n_features=1)
    
    # 记录训练过程中的参数变化（用于可视化梯度下降路径）
    weight_history = [model.weights[0]]
    bias_history = [model.bias]
    
    # 手动训练以记录参数历史
    learning_rate = 0.1
    epochs = 100
    
    for epoch in range(epochs):
        # 前向传播
        y_pred = model.forward(X)
        
        # 计算损失
        loss = model.compute_loss(y, y_pred)
        model.history['loss'].append(loss)
        
        # 计算梯度
        grad_w, grad_b = model.compute_gradients(X, y, y_pred)
        
        # 更新参数
        model.update_parameters(grad_w, grad_b, learning_rate)
        
        # 记录参数
        weight_history.append(model.weights[0])
        bias_history.append(model.bias)
        
        if (epoch + 1) % 20 == 0:
            print(f"   Epoch {epoch + 1}/{epochs}, Loss: {loss:.6f}")
    
    print(f"\n   训练完成！")
    print(f"   学习到的参数: weight={model.weights[0]:.4f}, bias={model.bias:.4f}")
    print(f"   真实参数: weight={true_weight}, bias={true_bias}")
    
    # 4. 可视化训练曲线
    print("\n4. 可视化训练曲线...")
    plt.figure(figsize=(8, 5))
    plt.plot(model.history['loss'], 'b-', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)
    plt.title('训练损失曲线', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/training_loss.png', dpi=100)
    plt.show()
    
    # 5. 可视化拟合结果
    print("\n5. 可视化拟合结果...")
    plt.figure(figsize=(8, 5))
    plt.scatter(X.squeeze(), y, alpha=0.6, label='数据点', edgecolors='white')
    x_line = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
    y_line = model.predict(x_line)
    plt.plot(x_line, y_line, 'r-', linewidth=2, label=f'拟合直线: y = {model.weights[0]:.2f}x + {model.bias:.2f}')
    plt.xlabel('X', fontsize=12)
    plt.ylabel('y', fontsize=12)
    plt.title('线性回归拟合结果', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/fit_result.png', dpi=100)
    plt.show()
    
    # 6. 可视化梯度下降路径
    print("\n6. 可视化梯度下降路径...")
    plot_gradient_descent_path(
        X, y,
        weight_history, bias_history,
        w_range=(-1, 5),
        b_range=(-2, 4),
        title="梯度下降优化路径"
    )
    
    # 7. 评估模型
    print("\n7. 模型评估...")
    evaluate_model(model, X, y, "全部数据")
    
    return model


def demo_multivariate_linear_regression():
    """多元线性回归演示"""
    print("\n" + "=" * 60)
    print("多元线性回归演示")
    print("=" * 60)
    
    # 1. 生成多维数据
    print("\n1. 生成多维数据...")
    X, y, true_weights, true_bias = generate_linear_data(
        n_samples=200,
        n_features=3,
        noise=0.3,
        random_state=42
    )
    print(f"   真实参数: weights={true_weights}, bias={true_bias:.4f}")
    print(f"   数据形状: X.shape={X.shape}, y.shape={y.shape}")
    
    # 2. 划分训练集和测试集
    print("\n2. 划分数据集...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_ratio=0.2)
    print(f"   训练集: {len(y_train)} 样本")
    print(f"   测试集: {len(y_test)} 样本")
    
    # 3. 训练模型
    print("\n3. 训练模型...")
    model = LinearRegression(n_features=3)
    model.fit(
        X_train, y_train,
        epochs=500,
        learning_rate=0.1,
        verbose=True,
        print_every=100
    )
    
    # 4. 评估模型
    print("\n4. 模型评估...")
    print("\n训练集:")
    evaluate_model(model, X_train, y_train, "训练集")
    print("\n测试集:")
    evaluate_model(model, X_test, y_test, "测试集")
    
    # 5. 可视化预测结果
    print("\n5. 可视化预测结果...")
    y_pred_test = model.predict(X_test)
    plot_prediction_comparison(y_test, y_pred_test, "多元线性回归预测结果")
    
    return model


def demo_learning_rate_comparison():
    """学习率对比演示"""
    print("\n" + "=" * 60)
    print("学习率对比演示")
    print("=" * 60)
    
    # 生成数据
    X, y = generate_1d_data(n_samples=100, weight=2.0, bias=1.0, noise=0.3)
    
    # 不同学习率
    learning_rates = [0.001, 0.01, 0.1, 0.5]
    colors = ['blue', 'green', 'red', 'purple']
    
    plt.figure(figsize=(12, 5))
    
    for lr, color in zip(learning_rates, colors):
        model = LinearRegression(n_features=1)
        model.fit(X, y, epochs=200, learning_rate=lr, verbose=False)
        plt.plot(model.history['loss'], color=color, linewidth=2, label=f'lr={lr}')
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)
    plt.title('不同学习率的收敛曲线对比', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/learning_rate_comparison.png', dpi=100)
    plt.show()


def main():
    """主函数"""
    import os
    
    # 创建结果目录
    os.makedirs('results', exist_ok=True)
    
    print("线性回归项目 - 完整训练演示")
    print("=" * 60)
    
    # 1. 一维线性回归
    demo_1d_linear_regression()
    
    # 2. 多元线性回归
    demo_multivariate_linear_regression()
    
    # 3. 学习率对比
    demo_learning_rate_comparison()
    
    print("\n" + "=" * 60)
    print("演示完成！结果保存在 results/ 目录")
    print("=" * 60)


if __name__ == "__main__":
    main()
