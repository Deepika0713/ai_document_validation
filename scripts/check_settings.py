from dotenv import load_dotenv
load_dotenv()
from app.config import Settings
s = Settings.from_env()
print(f"qwen_enabled:              {s.qwen_enabled}")
print(f"qwen_model_name:           {s.qwen_model_name}")
print(f"qwen_allow_download:       {s.qwen_allow_download}")
print(f"qwen_min_available_ram_gb: {s.qwen_min_available_ram_gb}")
print(f"qwen_device:               {s.qwen_device}")
print(f"qwen_max_image_side:       {s.qwen_max_image_side}")
print(f"qwen_timeout_seconds:      {s.qwen_timeout_seconds}")
