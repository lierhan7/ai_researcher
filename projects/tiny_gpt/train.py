"""
Tiny GPT 训练脚本

在文本数据上训练字符级语言模型。
"""

import os
import json
import time
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional

from model import TinyGPT, GPTConfig, CharTokenizer


class TextDataset(Dataset):
    """文本数据集"""
    
    def __init__(self, data: torch.Tensor, block_size: int):
        """
        Args:
            data: 编码后的文本 (token IDs)
            block_size: 序列长度
        """
        self.data = data
        self.block_size = block_size
    
    def __len__(self):
        return len(self.data) - self.block_size
    
    def __getitem__(self, idx):
        x = self.data[idx:idx + self.block_size]
        y = self.data[idx + 1:idx + self.block_size + 1]
        return x, y


def load_text_data(
    file_path: str,
    block_size: int = 256,
    train_ratio: float = 0.9
) -> Tuple[TextDataset, TextDataset, CharTokenizer]:
    """加载文本数据
    
    Args:
        file_path: 文本文件路径
        block_size: 序列长度
        train_ratio: 训练集比例
    
    Returns:
        (train_dataset, val_dataset, tokenizer)
    """
    # 读取文本
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    print(f"文本长度: {len(text):,} 字符")
    
    # 创建分词器
    tokenizer = CharTokenizer(text)
    print(f"词汇表大小: {tokenizer.vocab_size}")
    
    # 编码文本
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    
    # 划分训练集和验证集
    n = int(len(data) * train_ratio)
    train_data = data[:n]
    val_data = data[n:]
    
    print(f"训练集: {len(train_data):,} tokens")
    print(f"验证集: {len(val_data):,} tokens")
    
    # 创建数据集
    train_dataset = TextDataset(train_data, block_size)
    val_dataset = TextDataset(val_data, block_size)
    
    return train_dataset, val_dataset, tokenizer


@torch.no_grad()
def evaluate(
    model: TinyGPT,
    val_loader: DataLoader,
    device: str
) -> float:
    """评估模型
    
    Args:
        model: 模型
        val_loader: 验证数据加载器
        device: 设备
    
    Returns:
        平均损失
    """
    model.eval()
    total_loss = 0.0
    
    for x, y in val_loader:
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        total_loss += loss.item()
    
    return total_loss / len(val_loader)


def train(
    model: TinyGPT,
    train_loader: DataLoader,
    val_loader: DataLoader,
    max_iters: int = 5000,
    learning_rate: float = 3e-4,
    eval_interval: int = 500,
    device: str = 'cpu',
    save_dir: str = './results'
) -> Dict[str, List[float]]:
    """训练模型
    
    Args:
        model: 模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        max_iters: 最大迭代次数
        learning_rate: 学习率
        eval_interval: 评估间隔
        device: 设备
        save_dir: 保存目录
    
    Returns:
        训练历史
    """
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    
    # 训练历史
    history = {
        'train_loss': [],
        'val_loss': [],
        'iter': []
    }
    
    print(f"开始训练...")
    print(f"设备: {device}")
    print(f"参数量: {model.count_parameters():,}")
    print("=" * 60)
    
    best_val_loss = float('inf')
    train_iter = iter(train_loader)
    start_time = time.time()
    
    for step in range(max_iters):
        # 获取下一个 batch
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)
        
        x, y = x.to(device), y.to(device)
        
        # 前向传播
        model.train()
        _, loss = model(x, y)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 梯度裁剪
        optimizer.step()
        
        # 评估
        if (step + 1) % eval_interval == 0 or step == max_iters - 1:
            val_loss = evaluate(model, val_loader, device)
            
            history['train_loss'].append(loss.item())
            history['val_loss'].append(val_loss)
            history['iter'].append(step + 1)
            
            elapsed = time.time() - start_time
            print(f"Step {step + 1}/{max_iters} ({elapsed:.1f}s)")
            print(f"  训练损失: {loss.item():.4f}")
            print(f"  验证损失: {val_loss:.4f}")
            
            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                os.makedirs(save_dir, exist_ok=True)
                torch.save(model.state_dict(), os.path.join(save_dir, 'best_model.pth'))
                print(f"  ✓ 保存最佳模型 (val_loss={best_val_loss:.4f})")
    
    total_time = time.time() - start_time
    print("=" * 60)
    print(f"训练完成! 总时间: {total_time:.1f}s")
    print(f"最佳验证损失: {best_val_loss:.4f}")
    
    # 保存最终模型和历史
    torch.save(model.state_dict(), os.path.join(save_dir, 'final_model.pth'))
    
    with open(os.path.join(save_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    
    return history


def plot_history(history: Dict[str, List[float]], save_path: str = None):
    """绘制训练历史
    
    Args:
        history: 训练历史字典
        save_path: 保存路径
    """
    plt.figure(figsize=(10, 6))
    
    plt.plot(history['iter'], history['train_loss'], 'b-', linewidth=2, label='训练损失')
    plt.plot(history['iter'], history['val_loss'], 'r-', linewidth=2, label='验证损失')
    
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('训练曲线', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"图表已保存到: {save_path}")
    
    plt.show()


def create_sample_data(file_path: str):
    """创建示例数据"""
    sample_text = """To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles
And by opposing end them. To die: to sleep;
No more; and by a sleep to say we end
The heart-ache and the thousand natural shocks
That flesh is heir to, 'tis a consummation
Devoutly to be wish'd. To die, to sleep;
To sleep: perchance to dream: ay, there's the rub;
For in that sleep of death what dreams may come
When we have shuffled off this mortal coil,
Must give us pause: there's the respect
That makes calamity of so long life;
For who would bear the whips and scorns of time,
The oppressor's wrong, the proud man's contumely,
The pangs of despised love, the law's delay,
The insolence of office and the spurns
That patient merit of the unworthy takes,
When he himself might his quietus make
With a bare bodkin? who would fardels bear,
To grunt and sweat under a weary life,
But that the dread of something after death,
The undiscover'd country from whose bourn
No traveller returns, puzzles the will
And makes us rather bear those ills we have
Than fly to others that we know not of?
Thus conscience does make cowards of us all;
And thus the native hue of resolution
Is sicklied o'er with the pale cast of thought,
And enterprises of great pith and moment
With this regard their currents turn awry,
And lose the name of action.--Soft you now!
The fair Ophelia! Nymph, in thy orisons
Be all my sins remember'd.

ROMEO: But soft, what light through yonder window breaks?
It is the east, and Juliet is the sun.
Arise, fair sun, and kill the envious moon,
Who is already sick and pale with grief,
That thou her maid art far more fair than she.
Be not her maid since she is envious.
Her vestal livery is but sick and green,
And none but fools do wear it. Cast it off.
It is my lady, O, it is my love.
O, that she knew she were.
She speaks yet she says nothing. What of that?
Her eye discourses. I will answer it.
I am too bold. 'Tis not to me she speaks.
Two of the fairest stars in all the heaven,
Having some business, do entreat her eyes
To twinkle in their spheres till they return.
What if her eyes were there, they in her head?
The brightness of her cheek would shame those stars
As daylight doth a lamp; her eyes in heaven
Would through the airy region stream so bright
That birds would sing and think it were not night.
See how she leans her cheek upon her hand.
O, that I were a glove upon that hand,
That I might touch that cheek!

JULIET: Ay me!

ROMEO: She speaks.
O, speak again, bright angel! For thou art
As glorious to this night, being o'er my head,
As is a winged messenger of heaven
Unto the white-upturned wondering eyes
Of mortals that fall back to gaze on him
When he bestrides the lazy-pacing clouds
And sails upon the bosom of the air.

""" * 10  # 重复多次以获得更多训练数据
    
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(sample_text)
    
    print(f"创建示例数据: {file_path}")
    print(f"文本长度: {len(sample_text):,} 字符")


def main():
    """主函数"""
    # 配置
    config = GPTConfig(
        vocab_size=65,        # 会根据实际词汇表更新
        d_model=128,
        n_heads=4,
        n_layers=4,
        d_ff=512,
        max_seq_len=256,
        dropout=0.1
    )
    
    train_config = {
        'batch_size': 64,
        'max_iters': 3000,
        'learning_rate': 3e-4,
        'eval_interval': 500
    }
    
    # 设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 创建目录
    os.makedirs('data', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    print("=" * 60)
    print("Tiny GPT 训练")
    print("=" * 60)
    
    # 检查数据文件
    data_file = 'data/input.txt'
    if not os.path.exists(data_file):
        print(f"\n数据文件不存在，创建示例数据...")
        create_sample_data(data_file)
    
    # 加载数据
    print("\n加载数据...")
    train_dataset, val_dataset, tokenizer = load_text_data(
        data_file,
        block_size=config.max_seq_len
    )
    
    # 更新词汇表大小
    config.vocab_size = tokenizer.vocab_size
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config['batch_size'],
        shuffle=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_config['batch_size'],
        shuffle=False
    )
    
    # 保存分词器
    tokenizer.save('results/tokenizer.json')
    
    # 创建模型
    print("\n创建模型...")
    model = TinyGPT(config)
    print(f"模型参数量: {model.count_parameters():,}")
    
    # 保存配置
    with open('results/config.json', 'w') as f:
        json.dump({
            'vocab_size': config.vocab_size,
            'd_model': config.d_model,
            'n_heads': config.n_heads,
            'n_layers': config.n_layers,
            'd_ff': config.d_ff,
            'max_seq_len': config.max_seq_len,
            'dropout': config.dropout
        }, f, indent=2)
    
    # 训练
    print()
    history = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        max_iters=train_config['max_iters'],
        learning_rate=train_config['learning_rate'],
        eval_interval=train_config['eval_interval'],
        device=device
    )
    
    # 绘制训练曲线
    plot_history(history, save_path='results/training_curve.png')
    
    # 生成示例
    print("\n生成示例文本...")
    model.load_state_dict(torch.load('results/best_model.pth', map_location=device))
    model = model.to(device)
    
    prompt = "ROMEO:"
    prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    
    generated_ids = model.generate(
        prompt_ids,
        max_new_tokens=200,
        temperature=0.8,
        top_k=40
    )
    
    generated_text = tokenizer.decode(generated_ids[0].tolist())
    print(f"\n生成的文本:\n{generated_text}")
    
    print("\n所有结果已保存到 results/ 目录")


if __name__ == "__main__":
    main()
