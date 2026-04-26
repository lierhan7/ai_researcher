"""
Tiny GPT 文本生成脚本

加载训练好的模型并生成文本。
"""

import os
import json
import argparse
import torch
from model import TinyGPT, GPTConfig, CharTokenizer


def load_model_and_tokenizer(
    model_path: str = 'results/best_model.pth',
    config_path: str = 'results/config.json',
    tokenizer_path: str = 'results/tokenizer.json',
    device: str = 'cpu'
) -> tuple:
    """加载模型和分词器
    
    Args:
        model_path: 模型权重路径
        config_path: 配置文件路径
        tokenizer_path: 分词器路径
        device: 设备
    
    Returns:
        (model, tokenizer, config)
    """
    # 加载配置
    with open(config_path) as f:
        config_dict = json.load(f)
    
    config = GPTConfig(**config_dict)
    
    # 加载模型
    model = TinyGPT(config)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    
    # 加载分词器
    tokenizer = CharTokenizer.load(tokenizer_path)
    
    return model, tokenizer, config


def generate_text(
    model: TinyGPT,
    tokenizer: CharTokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = None,
    top_p: float = None,
    device: str = 'cpu'
) -> str:
    """生成文本
    
    Args:
        model: GPT 模型
        tokenizer: 分词器
        prompt: 提示文本
        max_new_tokens: 生成的新 token 数量
        temperature: 采样温度
        top_k: Top-K 采样
        top_p: Top-P 采样
        device: 设备
    
    Returns:
        生成的文本
    """
    # 编码 prompt
    prompt_ids = tokenizer.encode(prompt)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    
    # 生成
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p
        )
    
    # 解码
    generated_text = tokenizer.decode(output_ids[0].tolist())
    
    return generated_text


def interactive_mode(model, tokenizer, device):
    """交互式生成模式"""
    print("\n" + "=" * 60)
    print("交互式文本生成")
    print("=" * 60)
    print("输入提示文本开始生成（输入 'quit' 退出）")
    print("=" * 60)
    
    while True:
        prompt = input("\n> Prompt: ").strip()
        
        if prompt.lower() == 'quit':
            print("再见！")
            break
        
        if not prompt:
            continue
        
        # 生成文本
        generated = generate_text(
            model, tokenizer, prompt,
            max_new_tokens=200,
            temperature=0.8,
            top_k=40,
            device=device
        )
        
        print(f"\n生成的文本:\n{generated}")


def main():
    parser = argparse.ArgumentParser(description='Tiny GPT 文本生成')
    
    parser.add_argument('--prompt', type=str, default=None,
                       help='提示文本')
    parser.add_argument('--max_tokens', type=int, default=200,
                       help='生成的最大 token 数量')
    parser.add_argument('--temperature', type=float, default=0.8,
                       help='采样温度 (默认: 0.8)')
    parser.add_argument('--top_k', type=int, default=40,
                       help='Top-K 采样 (默认: 40)')
    parser.add_argument('--top_p', type=float, default=None,
                       help='Top-P 采样 (默认: None)')
    parser.add_argument('--interactive', action='store_true',
                       help='交互式模式')
    parser.add_argument('--model_path', type=str, default='results/best_model.pth',
                       help='模型路径')
    
    args = parser.parse_args()
    
    # 检查文件是否存在
    if not os.path.exists(args.model_path):
        print(f"错误: 模型文件不存在: {args.model_path}")
        print("请先运行 train.py 训练模型")
        return
    
    # 设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    
    # 加载模型
    print("加载模型...")
    model, tokenizer, config = load_model_and_tokenizer(
        model_path=args.model_path,
        device=device
    )
    print(f"模型参数量: {model.count_parameters():,}")
    print(f"词汇表大小: {tokenizer.vocab_size}")
    
    if args.interactive:
        # 交互式模式
        interactive_mode(model, tokenizer, device)
    elif args.prompt:
        # 单次生成
        print(f"\n提示: {args.prompt}")
        print(f"温度: {args.temperature}")
        print(f"Top-K: {args.top_k}")
        print(f"最大 tokens: {args.max_tokens}")
        
        generated = generate_text(
            model, tokenizer, args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            device=device
        )
        
        print(f"\n生成的文本:\n{'=' * 40}\n{generated}\n{'=' * 40}")
    else:
        # 默认示例
        prompts = [
            "ROMEO:",
            "To be or not to be",
            "The sun"
        ]
        
        print("\n生成示例:")
        print("=" * 60)
        
        for prompt in prompts:
            generated = generate_text(
                model, tokenizer, prompt,
                max_new_tokens=150,
                temperature=0.8,
                top_k=40,
                device=device
            )
            
            print(f"\n[Prompt: '{prompt}']")
            print("-" * 40)
            print(generated)
            print("-" * 40)


if __name__ == "__main__":
    main()
