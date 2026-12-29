@echo off
set RUN_OCR_INTEGRATION=1
set RUN_API_ML_INTEGRATION=1
.venv\Scripts\python.exe -m pytest tests\test_model_integration.py -v
