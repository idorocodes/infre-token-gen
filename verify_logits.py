import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from forward_pass import forward_pass  # your pure NumPy function

model_path = "smollm2-135m"  # or "HuggingFaceTB/SmolLM2-135M"
prompt = "The capital of Nigeria is"

# 1. Tokenize once so BOTH engines get identical input_ids
hf_tok = AutoTokenizer.from_pretrained(model_path)
inputs = hf_tok(prompt, return_tensors="pt")
input_ids_pt = inputs["input_ids"]           # PyTorch tensor: (1, T)
input_ids_np = input_ids_pt.numpy()          # NumPy array:    (1, T)

# 2. Run Hugging Face model in float32 + eval mode
hf_model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32)
hf_model.eval()
with torch.no_grad():
    hf_logits = hf_model(**inputs).logits.numpy()  # (1, T, 49152)

# 3. Run your pure NumPy forward pass
np_logits = forward_pass(input_ids_np)             # (1, T, 49152)

# 4. Compare!
abs_diff = np.abs(hf_logits - np_logits)
print("HF shape:   ", hf_logits.shape)
print("NumPy shape:", np_logits.shape)
print("Max diff:   ", abs_diff.max())
print("Mean diff:  ", abs_diff.mean())

# Check if top-1 next token matches at the last position
hf_next = int(np.argmax(hf_logits[0, -1]))
np_next = int(np.argmax(np_logits[0, -1]))
print(f"HF next token:    {hf_next} -> {repr(hf_tok.decode([hf_next]))}")
print(f"NumPy next token: {np_next} -> {repr(hf_tok.decode([np_next]))}")

# Pass/fail check (float32 matmul differences are typically ~1e-5 to 1e-3)
print("All close (atol=1e-3)?", np.allclose(hf_logits, np_logits, atol=1e-3))