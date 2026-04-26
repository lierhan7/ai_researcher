# 📝 Tiny GPT 项目

> 从零实现字符级 GPT 语言模型，理解 Transformer 架构

---

## 📚 项目概述

本项目实现一个小型 GPT (Generative Pre-trained Transformer) 模型，用于字符级文本生成。通过这个项目，你将：

1. **理解 GPT 架构**: Token Embedding + Position Encoding + Transformer Blocks
2. **掌握自回归生成**: 基于前文预测下一个 token
3. **实现采样策略**: Greedy、Temperature、Top-K、Top-P
4. **训练语言模型**: 在文本数据上训练

---

## 📁 项目结构

```
projects/tiny_gpt/
├── README.md              # 项目说明
├── model.py               # GPT 模型实现
├── train.py               # 训练脚本
├── generate.py            # 文本生成脚本
├── demo.ipynb             # 交互式演示
├── data/                  # 训练数据
│   └── input.txt          # 文本文件
└── results/               # 训练结果
    ├── model.pth          # 模型权重
    └── config.json        # 配置文件
```

---

## 🧮 核心概念

### GPT 架构

```
Token Embedding + Position Embedding
            ↓
    Transformer Block × N
    ├── Multi-Head Attention (Masked)
    ├── Add & Norm
    ├── Feed-Forward Network
    └── Add & Norm
            ↓
      Language Model Head
            ↓
        Vocabulary Logits
```

### 关键公式

**自注意力 (Masked)**:
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + \text{Mask}\right)V$$

**语言模型损失**:
$$\mathcal{L} = -\sum_{t=1}^{T} \log P(x_t | x_{<t})$$

---

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install torch numpy matplotlib
```

### 2. 准备数据

将训练文本放入 `data/input.txt`，例如：
```bash
# 下载莎士比亚文本作为示例
wget -O data/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

### 3. 训练模型

```bash
cd projects/tiny_gpt
python train.py
```

### 4. 生成文本

```bash
python generate.py --prompt "To be or not to be"
```

### 5. 交互式演示

```bash
jupyter notebook demo.ipynb
```

---

## 🔧 模型配置

```python
# 默认配置 (Tiny GPT)
config = {
    'vocab_size': 65,         # 字符词汇表大小
    'd_model': 128,           # 模型维度
    'n_heads': 4,             # 注意力头数
    'n_layers': 4,            # Transformer层数
    'd_ff': 512,              # FFN 隐藏层大小
    'max_seq_len': 256,       # 最大序列长度
    'dropout': 0.1,           # Dropout 率
    'batch_size': 64,         # 批次大小
    'learning_rate': 3e-4,    # 学习率
    'max_iters': 5000,        # 训练迭代次数
}
```

---

## 📊 预期结果

| 指标 | 数值 |
|------|------|
| 训练损失 | ~1.5 |
| 验证损失 | ~1.6 |
| 参数量 | ~300K |
| 训练时间 | ~5-10 分钟 |

生成示例：
```
> Prompt: "ROMEO:"
< Generated: "ROMEO: O, what light through yonder window breaks?..."
```

---

## 📈 拓展练习

1. **增大模型**: 增加层数/维度，观察效果
2. **使用 BPE 分词**: 替换字符级为子词级
3. **添加 KV-Cache**: 加速推理
4. **尝试不同数据**: 使用中文文本训练

---

## 📚 相关知识

- 05_transformer: Transformer 完整原理
- 05_transformer/09_gpt_from_scratch.ipynb: GPT 详解
- 05_transformer/10_kv_cache.ipynb: 推理优化

---

**Happy Learning! 🎓**
