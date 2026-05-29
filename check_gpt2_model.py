import os
import sys

print("=" * 60)
print("GPT-2 模型文件检查")
print("=" * 60)

model_dir = "models/gpt2"
required_files = [
    "config.json",
    "pytorch_model.bin",
    "tokenizer.json",
    "vocab.json",
    "merges.txt"
]

print(f"\n检查目录: {os.path.abspath(model_dir)}")
print()

if not os.path.exists(model_dir):
    print(f"❌ 目录不存在: {model_dir}")
    print(f"\n请创建目录:")
    print(f"  mkdir {model_dir}")
    sys.exit(1)

print(f"✓ 目录存在\n")

all_files_exist = True
for filename in required_files:
    filepath = os.path.join(model_dir, filename)
    if os.path.exists(filepath):
        size_mb = os.path.getsize(filepath) / (1024 * 1024)
        print(f"✓ {filename:20s} - {size_mb:6.2f} MB")
    else:
        print(f"❌ {filename:20s} - 文件缺失")
        all_files_exist = False

print()

if all_files_exist:
    print("=" * 60)
    print("✓ 所有文件都已就绪！")
    print("=" * 60)
    print("\n尝试加载模型...")
    
    try:
        from transformers import GPT2Model, GPT2Tokenizer
        
        print("正在加载模型权重...")
        model = GPT2Model.from_pretrained(model_dir)
        print(f"✓ 模型加载成功！参数量: {sum(p.numel() for p in model.parameters()):,}")
        
        print("\n正在加载tokenizer...")
        tokenizer = GPT2Tokenizer.from_pretrained(model_dir)
        print(f"✓ Tokenizer加载成功！词汇表大小: {len(tokenizer)}")
        
        print("\n" + "=" * 60)
        print("🎉 GPT-2模型完全可用！可以开始训练了！")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ 加载失败: {e}")
        print("\n请检查文件是否完整，特别是pytorch_model.bin文件")
        sys.exit(1)
else:
    print("=" * 60)
    print("❌ 缺少必要文件")
    print("=" * 60)
    print("\n请下载缺失的文件，参考 DOWNLOAD_GPT2.md")
    sys.exit(1)
