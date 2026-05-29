import os
import sys
import subprocess
from pathlib import Path

print("=" * 60)
print("GPT-2 模型下载脚本（使用 huggingface-cli）")
print("=" * 60)

os.environ.pop('HTTP_PROXY', None)
os.environ.pop('HTTPS_PROXY', None)
os.environ.pop('http_proxy', None)
os.environ.pop('https_proxy', None)
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

print("✓ 已清除代理设置")
print("✓ 已设置镜像: https://hf-mirror.com\n")

model_id = "openai-community/gpt2"
local_dir = Path("models/gpt2")

print(f"模型ID: {model_id}")
print(f"保存目录: {local_dir.absolute()}\n")

local_dir.mkdir(parents=True, exist_ok=True)

print("开始下载模型...")
print("-" * 60)

try:
    result = subprocess.run(
        [
            "huggingface-cli", "download",
            "--resume-download",
            model_id,
            "--local-dir", str(local_dir),
            "--local-dir-use-symlinks", "False"
        ],
        check=True,
        capture_output=False,
        text=True
    )
    print("\n✓ 下载命令执行成功！")
except subprocess.CalledProcessError as e:
    print(f"\n❌ 下载失败: {e}")
    print("\n请尝试手动下载:")
    print("1. 访问: https://hf-mirror.com/openai-community/gpt2/tree/main")
    print("2. 下载所有文件到 models/gpt2 目录")
    sys.exit(1)
except FileNotFoundError:
    print("\n❌ 未找到 huggingface-cli 命令")
    print("\n请先安装:")
    print("  pip install -U huggingface_hub")
    sys.exit(1)

print("\n" + "=" * 60)
print("检查下载结果")
print("=" * 60)

required_files = [
    "config.json",
    "pytorch_model.bin",
    "tokenizer.json",
    "vocab.json",
    "merges.txt"
]

missing_files = []
for filename in required_files:
    filepath = local_dir / filename
    if filepath.exists():
        file_size = filepath.stat().st_size / (1024 * 1024)
        print(f"✓ {filename:20s} - {file_size:6.2f} MB")
    else:
        print(f"❌ {filename:20s} - 文件缺失")
        missing_files.append(filename)

print()

if not missing_files:
    print("=" * 60)
    print("🎉 所有文件下载完成！")
    print("=" * 60)
    print("\n接下来请运行:")
    print("  python check_gpt2_model.py")
else:
    print("=" * 60)
    print("❌ 以下文件下载失败:")
    print("=" * 60)
    for filename in missing_files:
        print(f"  - {filename}")
    
    print("\n请手动下载这些文件:")
    print("1. 访问: https://hf-mirror.com/openai-community/gpt2/tree/main")
    print(f"2. 将文件放到: {local_dir.absolute()}")
    
    sys.exit(1)
