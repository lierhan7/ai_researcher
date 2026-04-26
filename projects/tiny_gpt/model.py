"""
Tiny GPT 模型实现

从零实现字符级 GPT 语言模型。
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from dataclasses import dataclass


@dataclass
class GPTConfig:
    """GPT 配置"""
    vocab_size: int = 65          # 词汇表大小
    d_model: int = 128            # 模型维度
    n_heads: int = 4              # 注意力头数
    n_layers: int = 4             # Transformer 层数
    d_ff: int = 512               # FFN 隐藏层大小
    max_seq_len: int = 256        # 最大序列长度
    dropout: float = 0.1          # Dropout 率
    bias: bool = True             # 是否使用偏置


class RMSNorm(nn.Module):
    """RMS 归一化 (比 LayerNorm 更高效)"""
    
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


class MultiHeadAttention(nn.Module):
    """多头自注意力"""
    
    def __init__(self, config: GPTConfig):
        super().__init__()
        
        assert config.d_model % config.n_heads == 0
        
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.d_head = config.d_model // config.n_heads
        
        # QKV 投影
        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=config.bias)
        
        # 输出投影
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        
        # Dropout
        self.dropout = nn.Dropout(config.dropout)
        
        # 注册因果掩码
        mask = torch.triu(torch.ones(config.max_seq_len, config.max_seq_len), diagonal=1)
        self.register_buffer('mask', mask.bool())
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, seq_len, d_model)
        Returns:
            output: (batch_size, seq_len, d_model)
        """
        batch_size, seq_len, _ = x.shape
        
        # 计算 QKV
        qkv = self.qkv_proj(x)  # (batch, seq, 3 * d_model)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.n_heads, self.d_head)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch, n_heads, seq, d_head)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # 计算注意力分数
        scale = 1.0 / math.sqrt(self.d_head)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # (batch, n_heads, seq, seq)
        
        # 应用因果掩码
        scores = scores.masked_fill(self.mask[:seq_len, :seq_len], float('-inf'))
        
        # Softmax
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # 计算输出
        out = torch.matmul(attn_weights, v)  # (batch, n_heads, seq, d_head)
        out = out.transpose(1, 2).reshape(batch_size, seq_len, self.d_model)
        
        return self.out_proj(out)


class FeedForward(nn.Module):
    """前馈网络 (SwiGLU 变体)"""
    
    def __init__(self, config: GPTConfig):
        super().__init__()
        
        self.w1 = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.w2 = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        self.w3 = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU: gate * up, then down
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class TransformerBlock(nn.Module):
    """Transformer 块"""
    
    def __init__(self, config: GPTConfig):
        super().__init__()
        
        self.norm1 = RMSNorm(config.d_model)
        self.attn = MultiHeadAttention(config)
        self.norm2 = RMSNorm(config.d_model)
        self.ffn = FeedForward(config)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm 架构
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class TinyGPT(nn.Module):
    """Tiny GPT 模型"""
    
    def __init__(self, config: GPTConfig):
        super().__init__()
        
        self.config = config
        
        # Token 嵌入
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        
        # 位置嵌入
        self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)
        
        # Dropout
        self.dropout = nn.Dropout(config.dropout)
        
        # Transformer 块
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])
        
        # 最终归一化
        self.norm = RMSNorm(config.d_model)
        
        # 语言模型头 (权重共享)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        
        # 权重共享: token embedding = lm_head
        self.token_embedding.weight = self.lm_head.weight
        
        # 初始化权重
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """初始化权重"""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(
        self, 
        input_ids: torch.Tensor, 
        targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            input_ids: (batch_size, seq_len)
            targets: (batch_size, seq_len)，用于计算损失
        
        Returns:
            logits: (batch_size, seq_len, vocab_size)
            loss: 如果提供 targets，返回交叉熵损失
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # Token 嵌入
        tok_emb = self.token_embedding(input_ids)
        
        # 位置嵌入
        positions = torch.arange(seq_len, device=device)
        pos_emb = self.position_embedding(positions)
        
        # 组合
        x = self.dropout(tok_emb + pos_emb)
        
        # Transformer 块
        for block in self.blocks:
            x = block(x)
        
        # 归一化
        x = self.norm(x)
        
        # 语言模型头
        logits = self.lm_head(x)
        
        # 计算损失
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                targets.view(-1),
                ignore_index=-1
            )
        
        return logits, loss
    
    def count_parameters(self) -> int:
        """统计参数数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None
    ) -> torch.Tensor:
        """生成文本
        
        Args:
            input_ids: 初始 token ID, (batch_size, seq_len)
            max_new_tokens: 生成的新 token 数量
            temperature: 采样温度
            top_k: Top-K 采样
            top_p: Top-P (nucleus) 采样
        
        Returns:
            生成的 token ID, (batch_size, seq_len + max_new_tokens)
        """
        self.eval()
        
        for _ in range(max_new_tokens):
            # 截断到最大长度
            idx_cond = input_ids if input_ids.size(1) <= self.config.max_seq_len else input_ids[:, -self.config.max_seq_len:]
            
            # 前向传播
            logits, _ = self.forward(idx_cond)
            
            # 取最后一个位置的 logits
            logits = logits[:, -1, :] / temperature
            
            # Top-K 采样
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            
            # Top-P 采样
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                
                # 移除累积概率超过 top_p 的 token
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                sorted_indices_to_remove[:, 0] = False
                
                indices_to_remove = sorted_indices_to_remove.scatter(
                    1, sorted_indices, sorted_indices_to_remove
                )
                logits[indices_to_remove] = float('-inf')
            
            # 采样
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # 拼接
            input_ids = torch.cat([input_ids, next_token], dim=1)
        
        return input_ids


class CharTokenizer:
    """字符级分词器"""
    
    def __init__(self, text: str = None):
        """初始化分词器
        
        Args:
            text: 用于构建词汇表的文本
        """
        if text is not None:
            # 构建词汇表
            chars = sorted(list(set(text)))
            self.char_to_idx = {ch: i for i, ch in enumerate(chars)}
            self.idx_to_char = {i: ch for i, ch in enumerate(chars)}
        else:
            self.char_to_idx = {}
            self.idx_to_char = {}
    
    @property
    def vocab_size(self) -> int:
        return len(self.char_to_idx)
    
    def encode(self, text: str) -> list:
        """将文本编码为 token ID 列表"""
        return [self.char_to_idx[ch] for ch in text]
    
    def decode(self, ids: list) -> str:
        """将 token ID 列表解码为文本"""
        return ''.join([self.idx_to_char[i] for i in ids])
    
    def save(self, path: str):
        """保存分词器"""
        import json
        with open(path, 'w') as f:
            json.dump({
                'char_to_idx': self.char_to_idx,
                'idx_to_char': {int(k): v for k, v in self.idx_to_char.items()}
            }, f)
    
    @classmethod
    def load(cls, path: str) -> 'CharTokenizer':
        """加载分词器"""
        import json
        tokenizer = cls()
        with open(path) as f:
            data = json.load(f)
            tokenizer.char_to_idx = data['char_to_idx']
            tokenizer.idx_to_char = {int(k): v for k, v in data['idx_to_char'].items()}
        return tokenizer


if __name__ == "__main__":
    # 测试模型
    print("=== Tiny GPT 模型测试 ===\n")
    
    config = GPTConfig()
    model = TinyGPT(config)
    
    print(f"模型配置:")
    print(f"  词汇表大小: {config.vocab_size}")
    print(f"  模型维度: {config.d_model}")
    print(f"  注意力头数: {config.n_heads}")
    print(f"  层数: {config.n_layers}")
    print(f"  参数量: {model.count_parameters():,}")
    
    # 测试前向传播
    batch_size, seq_len = 4, 32
    x = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    
    logits, loss = model(x, targets)
    print(f"\n前向传播测试:")
    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {logits.shape}")
    print(f"  损失: {loss.item():.4f}")
    
    # 测试生成
    print(f"\n生成测试:")
    prompt = torch.zeros((1, 1), dtype=torch.long)
    generated = model.generate(prompt, max_new_tokens=20, temperature=1.0)
    print(f"  生成的 token IDs: {generated[0].tolist()}")
