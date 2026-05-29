import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken
import numpy as np
import os
from tqdm import tqdm
from transformers import GPT2Model as HF_GPT2Model

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HTTP_PROXY'] = ''
os.environ['HTTPS_PROXY'] = ''
os.environ['http_proxy'] = ''
os.environ['https_proxy'] = ''
print(f"✓ 使用HuggingFace镜像: {os.environ['HF_ENDPOINT']}")
print(f"✓ 已禁用代理设置")

print("=" * 60)
print("第7章：指令微调 - 加载预训练模型")
print("=" * 60)

class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0
        self.d_out, self.num_heads = d_out, num_heads
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout  = nn.Dropout(dropout)
        self.register_buffer('mask', torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        queries = self.W_query(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        keys    = self.W_key(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values  = self.W_value(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        attn_scores = queries @ keys.transpose(2, 3)
        attn_scores.masked_fill_(self.mask[:num_tokens, :num_tokens].bool(), -torch.inf)
        attn_weights = self.dropout(F.softmax(attn_scores / self.head_dim**0.5, dim=-1))
        context_vecs = (attn_weights @ values).transpose(1, 2).contiguous().view(b, num_tokens, self.d_out)
        return self.out_proj(context_vecs)

class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))
    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.scale * (x - mean) / torch.sqrt(var + self.eps) + self.shift

class GELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(torch.sqrt(torch.tensor(2.0 / torch.pi)) * (x + 0.044715 * torch.pow(x, 3))))

class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]), GELU(), nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]))
    def forward(self, x): return self.layers(x)

class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(d_in=cfg["emb_dim"], d_out=cfg["emb_dim"], context_length=cfg["context_length"], num_heads=cfg["n_heads"], dropout=cfg["drop_rate"], qkv_bias=cfg["qkv_bias"])
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])
    def forward(self, x):
        x = x + self.drop_shortcut(self.att(self.norm1(x)))
        x = x + self.drop_shortcut(self.ff(self.norm2(x)))
        return x

class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)
    def forward(self, in_idx):
        b, seq_len = in_idx.shape
        x = self.tok_emb(in_idx) + self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        return self.out_head(x)

def assign(left, right):
    if left.shape != right.shape:
        raise ValueError(f"Shape 不匹配: {left.shape} vs {right.shape}")
    return nn.Parameter(torch.tensor(right))

def load_weights_into_gpt(gpt, params):
    gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params["wte.weight"])
    gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params["wpe.weight"])
    for b in range(len(gpt.trf_blocks)):
        q_w, k_w, v_w = np.split(params[f"h.{b}.attn.c_attn.weight"], 3, axis=-1)
        gpt.trf_blocks[b].att.W_query.weight = assign(gpt.trf_blocks[b].att.W_query.weight, q_w.T)
        gpt.trf_blocks[b].att.W_key.weight = assign(gpt.trf_blocks[b].att.W_key.weight, k_w.T)
        gpt.trf_blocks[b].att.W_value.weight = assign(gpt.trf_blocks[b].att.W_value.weight, v_w.T)
        q_b, k_b, v_b = np.split(params[f"h.{b}.attn.c_attn.bias"], 3, axis=-1)
        gpt.trf_blocks[b].att.W_query.bias = assign(gpt.trf_blocks[b].att.W_query.bias, q_b)
        gpt.trf_blocks[b].att.W_key.bias = assign(gpt.trf_blocks[b].att.W_key.bias, k_b)
        gpt.trf_blocks[b].att.W_value.bias = assign(gpt.trf_blocks[b].att.W_value.bias, v_b)
        gpt.trf_blocks[b].att.out_proj.weight = assign(gpt.trf_blocks[b].att.out_proj.weight, params[f"h.{b}.attn.c_proj.weight"].T)
        gpt.trf_blocks[b].att.out_proj.bias = assign(gpt.trf_blocks[b].att.out_proj.bias, params[f"h.{b}.attn.c_proj.bias"])
        gpt.trf_blocks[b].ff.layers[0].weight = assign(gpt.trf_blocks[b].ff.layers[0].weight, params[f"h.{b}.mlp.c_fc.weight"].T)
        gpt.trf_blocks[b].ff.layers[0].bias = assign(gpt.trf_blocks[b].ff.layers[0].bias, params[f"h.{b}.mlp.c_fc.bias"])
        gpt.trf_blocks[b].ff.layers[2].weight = assign(gpt.trf_blocks[b].ff.layers[2].weight, params[f"h.{b}.mlp.c_proj.weight"].T)
        gpt.trf_blocks[b].ff.layers[2].bias = assign(gpt.trf_blocks[b].ff.layers[2].bias, params[f"h.{b}.mlp.c_proj.bias"])
        gpt.trf_blocks[b].norm1.scale = assign(gpt.trf_blocks[b].norm1.scale, params[f"h.{b}.ln_1.weight"])
        gpt.trf_blocks[b].norm1.shift = assign(gpt.trf_blocks[b].norm1.shift, params[f"h.{b}.ln_1.bias"])
        gpt.trf_blocks[b].norm2.scale = assign(gpt.trf_blocks[b].norm2.scale, params[f"h.{b}.ln_2.weight"])
        gpt.trf_blocks[b].norm2.shift = assign(gpt.trf_blocks[b].norm2.shift, params[f"h.{b}.ln_2.bias"])
    gpt.final_norm.scale = assign(gpt.final_norm.scale, params["ln_f.weight"])
    gpt.final_norm.shift = assign(gpt.final_norm.shift, params["ln_f.bias"])
    gpt.out_head.weight = assign(gpt.out_head.weight, params["wte.weight"])

BASE_CONFIG = {"vocab_size": 50257, "context_length": 1024, "drop_rate": 0.0, "qkv_bias": True}
model_configs = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12, "hf_name": "gpt2"},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16, "hf_name": "gpt2-medium"},
}

print("\n可用模型:")
for name in model_configs.keys():
    print(f"  - {name}")

CHOOSE_MODEL = "gpt2-small (124M)"
print(f"\n✓ 选择模型: {CHOOSE_MODEL}")

hf_name = model_configs[CHOOSE_MODEL].pop("hf_name")
BASE_CONFIG.update(model_configs[CHOOSE_MODEL])
print(f"✓ HuggingFace 模型: {hf_name}")
print(f"✓ 配置: {BASE_CONFIG}")

print(f"\n正在加载预训练权重...")
os.makedirs("models/gpt2", exist_ok=True)

try:
    hf_model = HF_GPT2Model.from_pretrained(hf_name, cache_dir="models/gpt2")
    hf_state = hf_model.state_dict()
    print(f"✓ HuggingFace 模型加载成功")
except Exception as e:
    print(f"⚠ 无法从HuggingFace加载模型: {e}")
    print("尝试使用本地缓存...")
    hf_model = HF_GPT2Model.from_pretrained(hf_name)
    hf_state = hf_model.state_dict()

params = {}
params["wte.weight"] = hf_state["wte.weight"].numpy()
params["wpe.weight"] = hf_state["wpe.weight"].numpy()
params["ln_f.weight"] = hf_state["ln_f.weight"].numpy()
params["ln_f.bias"] = hf_state["ln_f.bias"].numpy()
for b in range(BASE_CONFIG["n_layers"]):
    params[f"h.{b}.attn.c_attn.weight"] = hf_state[f"h.{b}.attn.c_attn.weight"].numpy()
    params[f"h.{b}.attn.c_attn.bias"] = hf_state[f"h.{b}.attn.c_attn.bias"].numpy()
    params[f"h.{b}.attn.c_proj.weight"] = hf_state[f"h.{b}.attn.c_proj.weight"].numpy()
    params[f"h.{b}.attn.c_proj.bias"] = hf_state[f"h.{b}.attn.c_proj.bias"].numpy()
    params[f"h.{b}.mlp.c_fc.weight"] = hf_state[f"h.{b}.mlp.c_fc.weight"].numpy()
    params[f"h.{b}.mlp.c_fc.bias"] = hf_state[f"h.{b}.mlp.c_fc.bias"].numpy()
    params[f"h.{b}.mlp.c_proj.weight"] = hf_state[f"h.{b}.mlp.c_proj.weight"].numpy()
    params[f"h.{b}.mlp.c_proj.bias"] = hf_state[f"h.{b}.mlp.c_proj.bias"].numpy()
    params[f"h.{b}.ln_1.weight"] = hf_state[f"h.{b}.ln_1.weight"].numpy()
    params[f"h.{b}.ln_1.bias"] = hf_state[f"h.{b}.ln_1.bias"].numpy()
    params[f"h.{b}.ln_2.weight"] = hf_state[f"h.{b}.ln_2.weight"].numpy()
    params[f"h.{b}.ln_2.bias"] = hf_state[f"h.{b}.ln_2.bias"].numpy()
del hf_model, hf_state

model = GPTModel(BASE_CONFIG)
load_weights_into_gpt(model, params)
model.eval()
print(f"✓ 模型加载完毕 | 参数量: {sum(p.numel() for p in model.parameters()):,}")

tokenizer = tiktoken.get_encoding("gpt2")
print(f"✓ Tokenizer 加载完毕")

torch.save(model.state_dict(), "pretrained_model.pt")
print(f"✓ 预训练模型已保存到 pretrained_model.pt")

print("\n" + "=" * 60)
print("模型加载完成！")
print("=" * 60)
