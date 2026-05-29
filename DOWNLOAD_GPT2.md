# GPT-2 模型下载指南

## 🚀 快速开始（推荐）

### 方法一：使用自动下载脚本（最简单）

**步骤1：安装依赖**
```bash
pip install -U huggingface_hub
```

**步骤2：运行下载脚本**
```bash
python download_gpt2_model.py
```

**步骤3：验证模型**
```bash
python check_gpt2_model.py
```

**说明：**
- 脚本会自动尝试官方地址和国内镜像（hf-mirror.com）
- 下载失败会明确提示哪个文件失败
- 下载成功会自动检查所有文件是否完整

---

## 📦 手动下载（备用方案）

### 方法二：从HuggingFace官网下载

**下载地址：** https://huggingface.co/openai-community/gpt2/tree/main

**需要下载的文件：**
1. `config.json` - 模型配置文件 (~1KB)
2. `pytorch_model.bin` - 模型权重文件 (~500MB) ⚠️ 最大文件
3. `tokenizer.json` - Tokenizer配置 (~1MB)
4. `vocab.json` - 词汇表 (~1MB)
5. `merges.txt` - BPE合并规则 (~500KB)

**放置位置：**
```
E:\llm2\models\gpt2\
  ├─ config.json
  ├─ pytorch_model.bin
  ├─ tokenizer.json
  ├─ vocab.json
  └─ merges.txt
```

---

### 方法三：使用国内镜像（推荐）

**镜像地址：** https://hf-mirror.com/openai-community/gpt2/tree/main

下载同样的5个文件，放置到 `models/gpt2` 目录。

---

### 方法四：使用 huggingface-cli（命令行工具）

**步骤1：安装工具**
```bash
pip install -U huggingface_hub
```

**步骤2：设置镜像（Windows PowerShell）**
```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
```

**步骤3：下载模型**
```bash
huggingface-cli download --resume-download openai-community/gpt2 --local-dir models/gpt2 --local-dir-use-symlinks False
```

---

## ✅ 验证下载

运行检查脚本：
```bash
python check_gpt2_model.py
```

**预期输出：**
```
✓ config.json          -   0.00 MB
✓ pytorch_model.bin    - 499.23 MB
✓ tokenizer.json       -   1.04 MB
✓ vocab.json           -   1.02 MB
✓ merges.txt           -   0.45 MB

🎉 GPT-2模型完全可用！可以开始训练了！
```

---

## ❓ 常见问题

### Q1: 下载速度慢怎么办？
**A:** 使用国内镜像 `hf-mirror.com` 或使用下载工具（IDM、迅雷）

### Q2: pytorch_model.bin 下载失败？
**A:** 这是最大的文件（500MB），建议：
- 使用镜像站点
- 使用断点续传工具
- 分多次下载

### Q3: 找不到 pytorch_model.bin？
**A:** 新版本可能使用 `model.safetensors`，下载这个文件后重命名为 `pytorch_model.bin`

### Q4: 如何验证文件完整性？
**A:** 运行 `python check_gpt2_model.py`，脚本会自动检查文件大小和加载测试

---

## 📂 目录结构

下载完成后的项目结构：
```
E:\llm2\
  ├─ models\
  │   └─ gpt2\
  │       ├─ config.json
  │       ├─ pytorch_model.bin
  │       ├─ tokenizer.json
  │       ├─ vocab.json
  │       └─ merges.txt
  ├─ download_gpt2_model.py
  ├─ check_gpt2_model.py
  ├─ instruction-data.json
  └─ ch07_complete_training.py
```

---

## 🎯 下一步

模型下载完成后，运行训练脚本：
```bash
python ch07_complete_training.py
```

这将自动完成：
1. ✅ 加载预训练GPT-2模型
2. ✅ 加载指令数据集
3. ✅ 进行微调训练
4. ✅ 测试生成效果
5. ✅ 保存微调后的模型

---

**如有问题，请检查网络连接或尝试手动下载！** 🚀
