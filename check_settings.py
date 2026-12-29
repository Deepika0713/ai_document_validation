from dotenv import load_dotenv
load_dotenv()
from app.config import Settings
s = Settings.from_env()
print("qwen_enabled:", s.qwen_enabled)
print("qwen_min_available_ram_gb:", s.qwen_min_available_ram_gb)
print("qwen_device:", s.qwen_device)
print("qwen_allow_download:", s.qwen_allow_download)
print("qwen_model_name:", s.qwen_model_name)
