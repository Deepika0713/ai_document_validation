import torch
print(f"torch version: {torch.__version__}")
print(f"cuda available: {torch.cuda.is_available()}")
import numpy as np
x = torch.tensor([1.0, 2.0, 3.0])
print(f"tensor: {x}")
print("torch OK")
