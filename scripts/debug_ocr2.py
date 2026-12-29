import os
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["PADDLE_DISABLE_MKLDNN"] = "1"

import numpy as np
import cv2

image = np.full((360, 1000, 3), 255, dtype=np.uint8)
cv2.putText(image, "SYNTHETIC OCR TEST", (25, 190),
            cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 4, cv2.LINE_AA)

try:
    from paddleocr import PaddleOCR
    print("PaddleOCR imported OK")
    engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False, use_gpu=False)
    print("Engine created OK")
    raw = engine.ocr(image, cls=True)
    print(f"raw type: {type(raw)}, len: {len(raw) if raw else 0}")
    if raw:
        for page in raw:
            for item in page or []:
                print(f"  item: {item[1] if item and len(item)>1 else item}")
    print("OCR OK")
except Exception as e:
    import traceback
    print(f"EXCEPTION: {type(e).__name__}: {e}")
    traceback.print_exc()
