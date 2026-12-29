"""Phase Three: Verify real Qwen inference."""
import time
import psutil
import numpy as np
import cv2
from dotenv import load_dotenv
load_dotenv()

from app.services import qwen_service
from app.config import settings

print(f"Qwen enabled: {settings.qwen_enabled}")
print(f"RAM guard:    {settings.qwen_min_available_ram_gb} GB")
print(f"Device:       {settings.qwen_device}")
print(f"Allow DL:     {settings.qwen_allow_download}")

ram_before = psutil.virtual_memory().available / 1024**3
print(f"\nAvailable RAM before load: {ram_before:.2f} GB")

# Build a synthetic document image
image = np.full((600, 900, 3), 240, dtype=np.uint8)
cv2.rectangle(image, (30, 30), (870, 570), (20, 20, 20), 4)
for text, y in [
    ("GOVERNMENT OF INDIA", 120),
    ("AADHAAR CARD", 200),
    ("Name: Synthetic Test", 300),
    ("DOB: 01/01/1990", 380),
    ("UIDAI", 460),
]:
    cv2.putText(image, text, (60, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (10, 10, 10), 2)

print("\nRunning Qwen inference on synthetic Aadhaar image...")
t0 = time.monotonic()
result = qwen_service.analyze_with_qwen(image, "Aadhaar card", "Synthetic Test")
elapsed = time.monotonic() - t0

ram_after = psutil.virtual_memory().available / 1024**3
print(f"Inference time:  {elapsed:.1f}s")
print(f"RAM after load:  {ram_after:.2f} GB (delta: {ram_before - ram_after:.2f} GB)")
print(f"\nResult:")
print(f"  available:           {result.available}")
print(f"  detected_category:   {result.detected_category}")
print(f"  description_match:   {result.description_match}")
print(f"  quality_sufficient:  {result.quality_sufficient}")
print(f"  printed_document:    {result.printed_document}")
print(f"  handwritten_paper:   {result.handwritten_paper}")
print(f"  holder_name_hint:    {result.holder_name_hint}")
print(f"  error:               {result.error}")

if result.available:
    print("\nQwen inference: OK")
else:
    print(f"\nQwen inference: FAILED — {result.error}")
