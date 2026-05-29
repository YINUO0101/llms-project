import os
import sys
from pathlib import Path

print("=" * 60)
print("GPT-2 模型下载脚本")
print("=" * 60)

os.environ.pop('HTTP_PROXY', None)
os.environ.pop('HTTPS_PROXY', None)
os.environ.pop('http_proxy', None)
os.environ.pop('https_proxy', None)
print("✓ 已清除代理设置")

try:
    from huggingface_hub import hf_hub_download
    print("✓ huggingface_hub 已安装")
except ImportError:
    print("❌ 缺少 huggingface_hub 库")
    print("\n请先安装:")
    print("  pip install -U huggingface_hub")
    sys.exit(1)

model_id = "openai-community/gpt2"
local_dir = Path("models/gpt2")
required_files = [
    "config.json",
    "pytorch_model.bin",
    "tokenizer.json",
    "vocab.json",
    "merges.txt"
]

print(f"\n模型ID: {model_id}")
print(f"保存目录: {local_dir.absolute()}")
print(f"需要下载的文件: {len(required_files)} 个\n")

local_dir.mkdir(parents=True, exist_ok=True)

download_success = {}
failed_files = []

endpoints = [
    ("国内镜像", "https://hf-mirror.com"),
    ("官方地址", None)
]

for endpoint_name, endpoint_url in endpoints:
    print(f"\n尝试使用 {endpoint_name}...")
    print("-" * 60)
    
    if endpoint_url:
        os.environ['HF_ENDPOINT'] = endpoint_url
        print(f"✓ 已设置镜像: {endpoint_url}")
    else:
        if 'HF_ENDPOINT' in os.environ:
            del os.environ['HF_ENDPOINT']
        print("✓ 使用官方地址")
    
    all_success = True
    for filename in required_files:
        if filename in download_success:
            print(f"  ✓ {filename:20s} - 已下载")
            continue
        
        print(f"  正在下载 {filename}...", end=" ")
        
        try:
            filepath = hf_hub_download(
                repo_id=model_id,
                filename=filename,
                local_dir=str(local_dir),
                local_dir_use_symlinks=False
            )
            
            file_size = os.path.getsize(filepath) / (1024 * 1024)
            print(f"成功 ({file_size:.2f} MB)")
            download_success[filename] = filepath
            
        except Exception as e:
            print(f"失败")
            print(f"    错误: {str(e)[:100]}")
            all_success = False
            if filename not in failed_files:
                failed_files.append(filename)
    
    if all_success:
        print(f"\n✓ 所有文件下载成功！")
        break
    else:
        print(f"\n⚠ 部分文件下载失败，尝试下一个地址...")

print("\n" + "=" * 60)
print("下载结果检查")
print("=" * 60)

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
    print("\n验证模型是否可以正常加载。")
else:
    print("=" * 60)
    print("❌ 以下文件下载失败:")
    print("=" * 60)
    for filename in missing_files:
        print(f"  - {filename}")
    
    print("\n可能的解决方案:")
    print("1. 检查网络连接")
    print("2. 手动下载: https://huggingface.co/openai-community/gpt2/tree/main")
    print("3. 使用镜像: https://hf-mirror.com/openai-community/gpt2/tree/main")
    print(f"4. 将下载的文件放到: {local_dir.absolute()}")
    
    sys.exit(1)
