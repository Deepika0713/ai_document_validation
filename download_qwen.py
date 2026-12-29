"""Download Qwen2.5-VL-3B-Instruct weights from Hugging Face."""
import time
from dotenv import load_dotenv
load_dotenv()

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
print(f"Downloading {MODEL_ID} ...")
start = time.monotonic()

from transformers import AutoConfig, AutoProcessor, Qwen2_5_VLForConditionalGeneration
import torch

print("Step 1/3: Downloading config...")
config = AutoConfig.from_pretrained(MODEL_ID)
print(f"  model_type: {config.model_type}")
text_cfg = getattr(config, "text_config", None)
print(f"  hidden_size: {getattr(text_cfg, 'hidden_size', None)}")
print(f"  num_hidden_layers: {getattr(text_cfg, 'num_hidden_layers', None)}")

print("Step 2/3: Downloading processor...")
processor = AutoProcessor.from_pretrained(MODEL_ID)
print("  Processor OK")

print("Step 3/3: Downloading model weights (bfloat16, ~3.8 GB)...")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map="cpu",
    low_cpu_mem_usage=True,
)
elapsed = time.monotonic() - start
print(f"  Model loaded in {elapsed:.1f}s")
print(f"  Parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
print("Download and load: OK")
