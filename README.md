# 🤖 AI 初学者入门教程

> 从零开始，系统学习人工智能与深度学习

---

## 📚 课程大纲

### 📐 01 - Mathematics Fundamentals (数学基础)
| 序号 | 主题 | 文件 |
|------|------|------|
| 01 | Functions & Derivatives (函数与导数) | `01_functions_derivatives.ipynb` |
| 02 | Vectors, Matrices & Norms (向量、矩阵与范数) | `02_vectors_matrices_norms.ipynb` |
| 03 | Gradients & The Chain Rule (梯度与链式法则) | `03_gradients_chain_rule.ipynb` |
| 04 | The Jacobian Matrix (雅可比矩阵) | `04_jacobian_matrix.ipynb` |
| 05 | Hadamard Product (哈达玛积/逐元素运算) | `05_hadamard_product.ipynb` |
| 06 | Backpropagation in Python (反向传播实现) | `06_backprop_python.ipynb` |
| 07 | Probability Basics (概率基础) | `07_probability_basics.ipynb` |
| 08 | Entropy & KL Divergence (熵与KL散度) | `08_entropy_kl_divergence.ipynb` |
| 09 | Singular Value Decomposition (奇异值分解) | `09_svd.ipynb` |
| 10 | Moving Averages - EMA (指数移动平均) | `10_moving_averages.ipynb` |

### 🔥 02 - PyTorch Fundamentals (PyTorch 基础)
| 序号 | 主题 | 文件 |
|------|------|------|
| 01 | Creating Tensors (创建张量) | `01_creating_tensors.ipynb` |
| 02 | Tensor Operations (张量运算) | `02_tensor_operations.ipynb` |
| 03 | Indexing, Slicing & Broadcasting (索引、切片与广播) | `03_indexing_slicing_broadcasting.ipynb` |
| 04 | ⭐ Autograd (自动求导) | `04_autograd.ipynb` |
| 05 | GPU/Device Management (设备管理) | `05_device_management.ipynb` |
| 06 | DataLoader & Dataset (数据加载) | `06_dataloader_dataset.ipynb` |

### 🧠 03 - Neuron From Scratch (从零实现神经元)
| 序号 | 主题 | 文件 |
|------|------|------|
| 01 | What is a Neuron (什么是神经元) | `01_what_is_neuron.ipynb` |
| 02 | Linear Step: wx + b (线性变换) | `02_linear_step.ipynb` |
| 03 | Activation Functions (激活函数) | `03_activation_functions.ipynb` |
| 04 | Loss Functions (损失函数) | `04_loss_functions.ipynb` |
| 05 | Forward & Backward Pass (前向与反向传播) | `05_forward_backward.ipynb` |
| 06 | Gradient Descent & Learning Rate (梯度下降与学习率) | `06_gradient_descent.ipynb` |
| 07 | Neuron in Python (完整实现) | `07_neuron_implementation.ipynb` |

### 🔗 04 - Neural Networks (神经网络)
| 序号 | 主题 | 文件 |
|------|------|------|
| 01 | Network Architecture & Layers (网络架构与层) | `01_architecture_layers.ipynb` |
| 02 | Batch Normalization & Dropout (批归一化与Dropout) | `02_batchnorm_dropout.ipynb` |
| 03 | Optimizers: SGD, Adam (优化器) | `03_optimizers.ipynb` |
| 04 | Training Loop (训练循环) | `04_training_loop.ipynb` |
| 05 | Network Implementation (网络实现) | `05_network_implementation.ipynb` |

### 👁️ 05 - Transformer
| 序号 | 主题 | 文件 |
|------|------|------|
| 01 | Why Attention? (为什么需要注意力机制) | `01_why_attention.ipynb` |
| 02 | Self-Attention Mechanism (自注意力机制) | `02_self_attention.ipynb` |
| 03 | Multi-Head Attention (多头注意力) | `03_multi_head_attention.ipynb` |
| 04 | Positional Encoding (位置编码) | `04_positional_encoding.ipynb` |
| 05 | RMSNorm & LayerNorm (归一化层) | `05_normalization.ipynb` |
| 06 | Feed-Forward Network (前馈网络) | `06_feed_forward.ipynb` |
| 07 | Transformer Block Assembly (Transformer块组装) | `07_transformer_block.ipynb` |
| 08 | Tokenization Basics (分词基础) | `08_tokenization.ipynb` |
| 09 | GPT From Scratch (从零实现GPT) | `09_gpt_from_scratch.ipynb` |
| 10 | ⭐ KV-Cache & Inference Optimization (KV缓存与推理优化) | `10_kv_cache.ipynb` |

---

## 🎯 里程碑项目

| 项目 | 描述 | 文件夹 |
|------|------|--------|
| 📈 Linear Regression | 手写线性回归，巩固数学基础 | `projects/linear_regression/` |
| ✍️ MNIST Classifier | MNIST手写数字分类，掌握神经网络 | `projects/mnist_classifier/` |
| 📝 Tiny GPT | 字符级语言模型，理解Transformer | `projects/tiny_gpt/` |

---

## 🚀 学习路线

```
Week 1-2: 📐 Math Fundamentals
    ↓
Week 3:   🔥 PyTorch Fundamentals
    ↓
Week 4:   🧠 Neuron From Scratch → 📈 Project: Linear Regression
    ↓
Week 5-6: 🔗 Neural Networks → ✍️ Project: MNIST Classifier
    ↓
Week 7-8: 👁️ Transformer → 📝 Project: Tiny GPT
```

---

## 💻 环境配置

```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
.\venv\Scripts\activate   # Windows

# 安装依赖
pip install torch numpy matplotlib jupyter
```

---

## 📖 如何使用

1. 按顺序学习每个模块
2. 运行 Jupyter Notebook 中的代码
3. 完成每章末尾的练习
4. 在里程碑项目中应用所学知识

---

## 🔗 推荐资源

- [PyTorch 官方文档](https://pytorch.org/docs/)
- [3Blue1Brown - Neural Networks](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)
- [Andrej Karpathy - Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ)

---

**Happy Learning! 🎓**
