import json

with open(r"e:\llm2\ch03_attention_mechanisms.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

new_code = '''# GPT-2 的配置
GPT_CONFIG = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "drop_rate": 0.1,
}

# 模拟输入 (使用预计算的 GPT-2 token IDs)
# "Every effort moves you" 的 token IDs
text = "Every effort moves you"
token_ids = [6109, 3626, 6100, 345]  # 预计算的 token IDs
print(f"文本: '{text}'")
print(f"Token IDs: {token_ids}")
print(f"序列长度: {len(token_ids)}")

# Token + Position Embedding
torch.manual_seed(42)
token_emb = nn.Embedding(GPT_CONFIG["vocab_size"], GPT_CONFIG["emb_dim"])
pos_emb   = nn.Embedding(GPT_CONFIG["context_length"], GPT_CONFIG["emb_dim"])

batch_ids = torch.tensor([token_ids])  # (1, 4)
x = token_emb(batch_ids) + pos_emb(torch.arange(len(token_ids)))  # (1, 4, 768)
print(f"\\n嵌入后 shape: {x.shape}")'''

for cell in nb['cells']:
    if cell['cell_type'] == 'code' and 'source' in cell:
        source = ''.join(cell['source'])
        if 'tiktoken' in source or 'tokenizer.encode' in source:
            cell['source'] = new_code.split('\n')
            cell['source'] = [line + '\n' for line in cell['source'][:-1]] + [cell['source'][-1]]
            print(f"Updated cell with tiktoken reference")

with open(r"e:\llm2\ch03_attention_mechanisms.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("Notebook updated successfully!")
