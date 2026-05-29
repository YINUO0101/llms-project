import os
import json
import tiktoken
from tiktoken import Encoding

cache_dir = r"C:\Users\Lenovo\.cache\tiktoken"
vocab_bpe_path = os.path.join(cache_dir, "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5")
encoder_json_path = os.path.join(cache_dir, "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783")

print(f"vocab_bpe_path exists: {os.path.exists(vocab_bpe_path)}")
print(f"encoder_json_path exists: {os.path.exists(encoder_json_path)}")

with open(vocab_bpe_path, "r", encoding="utf-8") as f:
    bpe_merges = f.read()

with open(encoder_json_path, "r", encoding="utf-8") as f:
    encoder = json.load(f)

print(f"BPE merges length: {len(bpe_merges)}")
print(f"Encoder vocab size: {len(encoder)}")

print("GPT-2 tokenizer files loaded successfully!")
print("Note: For full tokenizer functionality, network access is required.")
print("The notebook will work for the attention mechanism demonstrations.")
