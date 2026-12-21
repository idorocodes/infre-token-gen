import numpy as np
from test_tokenizer import compiled as tokenizer
from load_model import tensors as weights
from load_model import get_w
import time


N_LAYERS = 30
D = 576
H = 9
H_KV = 3
D_K = 64
EPS = 1e-5
ROPE_THETA = 100000.0


def rms_norm(x, g, eps=EPS):
    rms = np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + eps)
    return (x / rms) * g


def silu(z):
    return z * (1.0 / (1.0 + np.exp(-z)))


def precompute_rope(seq_len, head_dim=D_K, theta=ROPE_THETA):
    # Frequencies for the first half of the head dimension
    freqs = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    t = np.arange(seq_len, dtype=np.float32)
    angles = np.outer(t, freqs)  # shape: (T, D_K // 2)
    # Match HuggingFace Llama non-interleaved layout: (1, 1, T, D_K)
    cos = np.cos(angles)[None, None, :, :]
    sin = np.sin(angles)[None, None, :, :]
    return np.concatenate([cos, cos], axis=-1), np.concatenate([sin, sin], axis=-1)


def apply_rope(x, cos, sin):
    # x shape: (B, n_heads, T, D_K)
    # Rotate halves (HuggingFace / SmolLM2 uses rope_interleaved=False)
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rotated = np.concatenate([-x2, x1], axis=-1)
    return (x * cos) + (rotated * sin)


def softmax(x):
    x_max = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=-1, keepdims=True)


def forward_pass(token_ids):
    B, T = token_ids.shape
    W_emb = get_w("model.embed_tokens.weight")
    x = W_emb[token_ids]

    cos, sin = precompute_rope(T)

    mask = np.triu(np.ones((T, T), dtype=np.float32), k=1) * -1e9

    for i in range(N_LAYERS):
        prefix = f"model.layers.{i}"

        # --- Attention Block ---
        # Step 2: RMSNorm before Attention
        h = rms_norm(x, get_w(f"{prefix}.input_layernorm.weight"))

        # Project to Q, K, V (Note: PyTorch linear weights are stored transposed as .T)
        q = (
            (h @ get_w(f"{prefix}.self_attn.q_proj.weight").T)
            .reshape(B, T, H, D_K)
            .transpose(0, 2, 1, 3)
        )
        k = (
            (h @ get_w(f"{prefix}.self_attn.k_proj.weight").T)
            .reshape(B, T, H_KV, D_K)
            .transpose(0, 2, 1, 3)
        )
        v = (
            (h @ get_w(f"{prefix}.self_attn.v_proj.weight").T)
            .reshape(B, T, H_KV, D_K)
            .transpose(0, 2, 1, 3)
        )

        # Apply RoPE to Q and K
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # Grouped Query Attention (GQA): repeat each K/V head 3 times so 3 -> 9 heads
        repeats = H // H_KV  # 9 // 3 = 3
        k = np.repeat(k, repeats, axis=1)
        v = np.repeat(v, repeats, axis=1)

        # Scaled dot-product attention
        scores = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(D_K)
        scores = scores + mask
        attn_weights = softmax(scores)

        # Mix values and merge 9 heads back into 576
        attn_out = (attn_weights @ v).transpose(0, 2, 1, 3).reshape(B, T, D)
        attn_out = attn_out @ get_w(f"{prefix}.self_attn.o_proj.weight").T

        # Residual connection
        x = x + attn_out

        # --- SwiGLU MLP Block ---
        # Step 4a: RMSNorm before MLP
        h = rms_norm(x, get_w(f"{prefix}.post_attention_layernorm.weight"))

        # Step 4b: SwiGLU (gate * up -> down)
        gate = silu(h @ get_w(f"{prefix}.mlp.gate_proj.weight").T)
        up = h @ get_w(f"{prefix}.mlp.up_proj.weight").T
        mlp_out = (gate * up) @ get_w(f"{prefix}.mlp.down_proj.weight").T

        # Residual connection
        x = x + mlp_out

    # Step 6: Final Norm -> Logits
    x = rms_norm(x, get_w("model.norm.weight"))

    # Tied embeddings: reuse W_emb.T as the final output projection
    logits = x @ W_emb.T  # shape: (B, T, 49152)
    return logits




def tests():
    # 1. Test the forward pass with sample token IDs
    sample_ids = np.array([[1, 200, 300, 400]], dtype=np.int64)
    logits = forward_pass(sample_ids)

    print("=== Basic Forward Pass Test ===")
    print("Input shape:", sample_ids.shape)
    print("Logits shape:", logits.shape)

    next_token_id = int(np.argmax(logits[0, -1]))
    print("Predicted next token ID:", next_token_id)

    # 2. Test with a real text prompt
    text = "The capital of Nigeria is"
    encoded = tokenizer.encode(text)
    token_ids = encoded.ids

    print("\n=== Text Generation Test ===")
    print("Prompt:", text)
    print("Tokens:", encoded.tokens)
    print("Token IDs:", token_ids)

    # 3. Generate new tokens
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    max_new_tokens = 100
    generated_count = 0

    print("\nGenerating:", text, end="", flush=True)

    total_start = time.perf_counter()

    for step in range(max_new_tokens):
        step_start = time.perf_counter()

        sample_ids = np.array([token_ids], dtype=np.int64)
        logits = forward_pass(sample_ids)

        # Select the most likely next token
        next_id = int(np.argmax(logits[0, -1]))

        step_time = time.perf_counter() - step_start

        print(
            f"\n[Step {step + 1}] Input: {sample_ids.shape}, "
            f"Logits: {logits.shape} | Time: {step_time:.3f}s",
            flush=True
        )

        # Stop if the model generates EOS
        if next_id == eos_id:
            print("\n[EOS token generated]")
            break

        # Append the predicted token to the sequence
        token_ids.append(next_id)
        generated_count += 1

        # Decode and display the generated token
        print(tokenizer.decode([next_id]), end="", flush=True)

    total_time = time.perf_counter() - total_start
    tok_per_sec = generated_count / total_time if total_time > 0 else 0

    print(f"\n\nGeneration complete.")
    print(f"Generated {generated_count} tokens in {total_time:.2f}s ({tok_per_sec:.2f} tok/s)")


if __name__ == "__main__":
    tests()