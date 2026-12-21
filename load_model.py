from safetensors.numpy import load_file
import numpy as np
import ml_dtypes


tensors = load_file("smollm2-135m/model.safetensors")

def get_w(key):
    # Convert from bfloat16/float16 to float32 so NumPy math works smoothly
    return tensors[key].astype(np.float32)

