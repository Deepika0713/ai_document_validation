from transformers import AutoConfig
config = AutoConfig.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")
print(f"model_type: {config.model_type}")
text_cfg = getattr(config, "text_config", None)
print(f"text_config type: {type(text_cfg)}")
print(f"text_config: {text_cfg}")
# Try direct attributes
print(f"config.hidden_size: {getattr(config, 'hidden_size', 'NOT_FOUND')}")
print(f"config.num_hidden_layers: {getattr(config, 'num_hidden_layers', 'NOT_FOUND')}")
# Check all config keys
print(f"config keys: {list(config.to_dict().keys())[:20]}")
