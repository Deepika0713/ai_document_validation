import psutil
import shutil
from pathlib import Path

mem = psutil.virtual_memory()
print(f"Total RAM:     {mem.total / 1024**3:.2f} GB")
print(f"Available RAM: {mem.available / 1024**3:.2f} GB")
print(f"Used RAM:      {mem.used / 1024**3:.2f} GB")

hf_cache = Path.home() / ".cache" / "huggingface"
disk = shutil.disk_usage(hf_cache.drive if hf_cache.drive else "/")
print(f"Free disk:     {disk.free / 1024**3:.2f} GB")

# Check if model is already cached
model_cache = hf_cache / "hub" / "models--Qwen--Qwen2.5-VL-3B-Instruct"
print(f"Model cached:  {model_cache.exists()}")
if model_cache.exists():
    size = sum(f.stat().st_size for f in model_cache.rglob("*") if f.is_file())
    print(f"Cache size:    {size / 1024**3:.2f} GB")
