import traceback
import numpy as np
import cv2

image = np.full((360, 1000, 3), 255, dtype=np.uint8)
cv2.putText(image, "SYNTHETIC OCR TEST", (25, 190),
            cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 4, cv2.LINE_AA)

try:
    from paddleocr import PaddleOCR
    print("PaddleOCR imported OK")
    try:
        engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
    except TypeError as e:
        print(f"TypeError on init: {e}")
        engine = PaddleOCR(lang="en")
    print("Engine created OK")
    try:
        raw = engine.ocr(image, cls=True)
    except TypeError as e:
        print(f"TypeError on ocr(cls=True): {e}")
        raw = engine.ocr(image)
    print(f"raw type: {type(raw)}")
    print(f"raw: {raw}")
except Exception as e:
    print(f"EXCEPTION: {type(e).__name__}: {e}")
    traceback.print_exc()
