import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = ['SimHei', 'Arial Unicode MS', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False

torch.manual_seed(42)

print("=" * 60)
print("第3章：注意力机制 - 运行验证")
print("=" * 60)

inputs = torch.tensor(
    [[0.43, 0.15, 0.89],
     [0.55, 0.87, 0.66],
     [0.57, 0.85, 0.64],
     [0.22, 0.58, 0.33],
     [0.77, 0.25, 0.10],
     [0.05, 0.80, 0.55]]
)

print(f"\n输入序列 shape: {inputs.shape}")
print(f"→ {inputs.shape[0]} 个 token，每个 {inputs.shape[1]} 维")

print("\n" + "=" * 60)
print("3.2 简化的自注意力")
print("=" * 60)

query = inputs[1]
attn_scores = torch.empty(inputs.shape[0])
for i, x_i in enumerate(inputs):
    attn_scores[i] = torch.dot(query, x_i)

print(f"\n注意力分数 (原始点积): {attn_scores}")

attn_weights = F.softmax(attn_scores, dim=0)
print(f"注意力权重 (softmax后): {attn_weights}")
print(f"权重之和: {attn_weights.sum():.4f}")

context_vec = torch.zeros(query.shape)
for i, x_i in enumerate(inputs):
    context_vec += attn_weights[i] * x_i

print(f"\nx₂ 的上下文向量: {context_vec}")

print("\n" + "=" * 60)
print("3.3 带可学习参数的自注意力 (Q/K/V)")
print("=" * 60)

x_2 = inputs[1]
d_in = inputs.shape[1]
d_out = 2

torch.manual_seed(123)
W_query = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_key   = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_value = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)

query_2 = x_2 @ W_query
keys = inputs @ W_key
values = inputs @ W_value

print(f"\nx₂ 的 Query: {query_2}")
print(f"Keys shape:   {keys.shape}")
print(f"Values shape: {values.shape}")

attn_scores_2 = query_2 @ keys.T
d_k = keys.shape[-1]
attn_weights_2 = F.softmax(attn_scores_2 / d_k**0.5, dim=-1)
context_vec_2 = attn_weights_2 @ values

print(f"\n注意力权重 (scaled): {attn_weights_2}")
print(f"x₂ 的上下文向量: {context_vec_2}")

class SelfAttention_v1(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.W_query = nn.Parameter(torch.rand(d_in, d_out))
        self.W_key   = nn.Parameter(torch.rand(d_in, d_out))
        self.W_value = nn.Parameter(torch.rand(d_in, d_out))

    def forward(self, x):
        queries = x @ self.W_query
        keys    = x @ self.W_key
        values  = x @ self.W_value
        attn_scores = queries @ keys.T
        attn_weights = F.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        context_vecs = attn_weights @ values
        return context_vecs

torch.manual_seed(123)
sa_v1 = SelfAttention_v1(d_in=3, d_out=2)
output = sa_v1(inputs)
print(f"\nSelfAttention_v1 输出 shape: {output.shape}")
print(f"输出:\n{output}")

print("\n" + "=" * 60)
print("3.4 因果注意力 (Causal Attention)")
print("=" * 60)

class CausalAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()
        self.d_out = d_out
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout  = nn.Dropout(dropout)
        self.register_buffer(
            'mask',
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        queries = self.W_query(x)
        keys    = self.W_key(x)
        values  = self.W_value(x)
        attn_scores = queries @ keys.transpose(1, 2)
        attn_scores.masked_fill_(
            self.mask[:num_tokens, :num_tokens].bool(),
            -torch.inf
        )
        attn_weights = F.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)
        context_vecs = attn_weights @ values
        return context_vecs

torch.manual_seed(123)
context_length = 6
d_in = 3
d_out = 2

ca = CausalAttention(d_in, d_out, context_length, dropout=0.0)
batch = inputs.unsqueeze(0)
output = ca(batch)

print(f"\n输入 shape: {batch.shape}")
print(f"输出 shape: {output.shape}")

print("\n" + "=" * 60)
print("3.7 多头注意力 (Multi-Head Attention)")
print("=" * 60)

class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out 必须能被 num_heads 整除"
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout  = nn.Dropout(dropout)
        self.register_buffer(
            'mask',
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        queries = self.W_query(x)
        keys    = self.W_key(x)
        values  = self.W_value(x)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        keys    = keys.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values  = values.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        attn_scores = queries @ keys.transpose(2, 3)
        attn_scores.masked_fill_(
            self.mask[:num_tokens, :num_tokens].bool(),
            -torch.inf
        )
        attn_weights = F.softmax(attn_scores / self.head_dim**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)
        context_vecs = attn_weights @ values
        context_vecs = context_vecs.transpose(1, 2).contiguous().view(b, num_tokens, self.d_out)
        context_vecs = self.out_proj(context_vecs)
        return context_vecs

torch.manual_seed(123)
d_in = 3
d_out = 4
num_heads = 2

mha = MultiHeadAttention(d_in, d_out, context_length, 0.0, num_heads)
output = mha(batch)

print(f"\n输入 shape:  {batch.shape}")
print(f"输出 shape:  {output.shape}")
print(f"\n每个头的维度: {d_out // num_heads}")
print(f"头数: {num_heads}")
print(f"总输出维度: {d_out}")

print("\n" + "=" * 60)
print("3.8 完整流程回顾 (使用 GPT-2 配置)")
print("=" * 60)

GPT_CONFIG = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "drop_rate": 0.1,
}

text = "Every effort moves you"
token_ids = [6109, 3626, 6100, 345]
print(f"\n文本: '{text}'")
print(f"Token IDs: {token_ids}")
print(f"序列长度: {len(token_ids)}")

torch.manual_seed(42)
token_emb = nn.Embedding(GPT_CONFIG["vocab_size"], GPT_CONFIG["emb_dim"])
pos_emb   = nn.Embedding(GPT_CONFIG["context_length"], GPT_CONFIG["emb_dim"])

batch_ids = torch.tensor([token_ids])
x = token_emb(batch_ids) + pos_emb(torch.arange(len(token_ids)))
print(f"\n嵌入后 shape: {x.shape}")

torch.manual_seed(42)
mha = MultiHeadAttention(
    d_in=GPT_CONFIG["emb_dim"],
    d_out=GPT_CONFIG["emb_dim"],
    context_length=GPT_CONFIG["context_length"],
    dropout=GPT_CONFIG["drop_rate"],
    num_heads=GPT_CONFIG["n_heads"]
)

output = mha(x)

print(f"\nMHA 输入 shape: {x.shape}")
print(f"MHA 输出 shape: {output.shape}")
print(f"\n→ 输入输出 shape 完全相同！这是 Transformer 的关键特性")
print(f"→ 使得多层堆叠成为可能")

total_params = sum(p.numel() for p in mha.parameters())
print(f"\nMHA 参数量: {total_params:,}")

print("\n" + "=" * 60)
print("✅ 所有测试通过！Notebook 核心内容运行成功！")
print("=" * 60)
