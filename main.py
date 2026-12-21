from safetensors import safe_open
import pandas as pd
import numpy as np
import torch
from test_tokenizer import tokenizer


tensors = {}
print("loading model")
with safe_open("smollm2-135m/model.safetensors", framework="pt", device="cpu") as f:
    for k in f.keys():
       t = f.get_tensor(k)
       tensors[k] = t.float() if t.dtype == torch.bfloat16 else t
        
print(tensors)


