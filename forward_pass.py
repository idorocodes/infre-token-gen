import time
import numpy as np
from test_tokenizer import compiled as tokenizer
from load_model import get_w

N_LAYERS = 30
D = 576
H = 9
H_KV = 3
D_K = 64
EPS = 1e-5
ROPE_THETA = 100000.0
MAX_SEQ_LEN = 2048


def rms_norm(x, g, eps=EPS):
    rms = np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + eps)
    return (x / rms) * g


def silu(z):
    return z * (1.0 / (1.0 + np.exp(-z)))


def precompute_rope(seq_len, head_dim=D_K, theta=ROPE_THETA):
    freqs = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    t = np.arange(seq_len, dtype=np.float32)
    angles = np.outer(t, freqs)
    cos = np.cos(angles)[None, None, :, :]
    sin = np.sin(angles)[None, None, :, :]
    return np.concatenate([cos, cos], axis=-1), np.concatenate([sin, sin], axis=-1)


def apply_rope(x, cos, sin):
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rotated = np.concatenate([-x2, x1], axis=-1)
    return (x * cos) + (rotated * sin)


def softmax(x, axis=-1):
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


# --- PRECOMPUTE ONCE AT STARTUP ---
COS_ALL, SIN_ALL = precompute_rope(MAX_SEQ_LEN)

W_EMB = np.ascontiguousarray(get_w("model.embed_tokens.weight"), dtype=np.float32)
W_EMB_T = np.ascontiguousarray(W_EMB.T, dtype=np.float32)
W_NORM = np.ascontiguousarray(get_w("model.norm.weight"), dtype=np.float32)

LAYERS = []
for i in range(N_LAYERS):
    LAYERS.append(
        {
            "in_norm": np.ascontiguousarray(
                get_w(f"model.layers.{i}.input_layernorm.weight"), dtype=np.float32
            ),
            "q_T": np.ascontiguousarray(
                get_w(f"model.layers.{i}.self_attn.q_proj.weight").T, dtype=np.float32
            ),
            "k_T": np.ascontiguousarray(
                get_w(f"model.layers.{i}.self_attn.k_proj.weight").T, dtype=np.float32
            ),
            "v_T": np.ascontiguousarray(
                get_w(f"model.layers.{i}.self_attn.v_proj.weight").T, dtype=np.float32
            ),
            "o_T": np.ascontiguousarray(
                get_w(f"model.layers.{i}.self_attn.o_proj.weight").T, dtype=np.float32
            ),
            "post_norm": np.ascontiguousarray(
                get_w(f"model.layers.{i}.post_attention_layernorm.weight"),
                dtype=np.float32,
            ),
            "gate_T": np.ascontiguousarray(
                get_w(f"model.layers.{i}.mlp.gate_proj.weight").T, dtype=np.float32
            ),
            "up_T": np.ascontiguousarray(
                get_w(f"model.layers.{i}.mlp.up_proj.weight").T, dtype=np.float32
            ),
            "down_T": np.ascontiguousarray(
                get_w(f"model.layers.{i}.mlp.down_proj.weight").T, dtype=np.float32
            ),
        }
    )


def forward_pass(input_ids, kv_cache=None, last_token_only=False):
    B, T = input_ids.shape
    x = W_EMB[input_ids]  # (B, T, D)

    past_len = 0 if kv_cache is None else kv_cache[0][0].shape[2]
    total_len = past_len + T

    cos = COS_ALL[:, :, past_len:total_len, :]
    sin = SIN_ALL[:, :, past_len:total_len, :]

    new_kv_cache = []
    n_rep = H // H_KV
    scale = 1.0 / np.sqrt(D_K)

    for i in range(N_LAYERS):
        lw = LAYERS[i]

        # 1. Input RMSNorm
        norm1 = rms_norm(x, lw["in_norm"])

        # 2. Q, K, V projections
        q = (norm1 @ lw["q_T"]).reshape(B, T, H, D_K).transpose(0, 2, 1, 3)
        k = (norm1 @ lw["k_T"]).reshape(B, T, H_KV, D_K).transpose(0, 2, 1, 3)
        v = (norm1 @ lw["v_T"]).reshape(B, T, H_KV, D_K).transpose(0, 2, 1, 3)

        # 3. RoPE
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # 4. Append to KV cache
        if kv_cache is not None:
            k_past, v_past = kv_cache[i]
            k = np.concatenate([k_past, k], axis=2)
            v = np.concatenate([v_past, v], axis=2)
        new_kv_cache.append((k, v))

        # 5. Repeat K, V heads for GQA
        k_rep = np.repeat(k, n_rep, axis=1)
        v_rep = np.repeat(v, n_rep, axis=1)

        # 6. Attention
        scores = (q @ k_rep.transpose(0, 1, 3, 2)) * scale
        if T > 1:
            mask = np.triu(np.ones((T, total_len), dtype=bool), k=1 + past_len)
            scores = np.where(mask, -np.inf, scores)

        attn_out = (
            (softmax(scores, axis=-1) @ v_rep).transpose(0, 2, 1, 3).reshape(B, T, D)
        )
        x = x + (attn_out @ lw["o_T"])

        # 7. SwiGLU MLP
        norm2 = rms_norm(x, lw["post_norm"])
        x = x + ((silu(norm2 @ lw["gate_T"]) * (norm2 @ lw["up_T"])) @ lw["down_T"])

    # Final norm & LM head
    x = rms_norm(x, W_NORM)
    if last_token_only:
        x = x[:, -1:, :]
    logits = x @ W_EMB_T

    return logits, new_kv_cache


def sample_next_token(
    logits, token_ids, temperature=0.3, top_k=10, top_p=0.9, repetition_penalty=1.15
):
    logits = logits.astype(np.float32, copy=True)

    # 1. Repetition penalty
    if repetition_penalty != 1.0:
        for tid in set(token_ids):
            if logits[tid] > 0:
                logits[tid] /= repetition_penalty
            else:
                logits[tid] *= repetition_penalty

    # 2. Greedy fallback
    if temperature <= 0:
        return int(np.argmax(logits))

    # 3. Temperature
    logits = logits / temperature

    # 4. Top-k filtering
    if top_k is not None and top_k > 0:
        top_k = min(top_k, logits.shape[-1])
        threshold = np.partition(logits, -top_k)[-top_k]
        logits[logits < threshold] = -np.inf

    # 5. Top-p (nucleus) filtering
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_indices = np.argsort(logits)[::-1]
        sorted_logits = logits[sorted_indices]
        sorted_probs = softmax(sorted_logits, axis=-1)
        cumulative_probs = np.cumsum(sorted_probs)

        to_remove = cumulative_probs > top_p
        to_remove[1:] = to_remove[:-1].copy()
        to_remove[0] = False

        logits[sorted_indices[to_remove]] = -np.inf

    probs = softmax(logits, axis=-1)
    return int(np.random.choice(len(probs), p=probs))


def generate(
    prompt,
    max_new_tokens=50,
    temperature=0.3,
    top_k=10,
    top_p=0.9,
    repetition_penalty=1.15,
):
    encoded = tokenizer.encode(prompt)
    token_ids = list(encoded.ids)
    eos_id = tokenizer.token_to_id("<|endoftext|>")

    print(prompt, end="", flush=True)

    start_time = time.perf_counter()
    generated_count = 0

    # Prefill (only compute logits for the last token)
    input_ids = np.array([token_ids], dtype=np.int64)
    logits, kv_cache = forward_pass(input_ids, kv_cache=None, last_token_only=True)
    next_id = sample_next_token(
        logits[0, -1],
        token_ids,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
    )

    # Decode
    for _ in range(max_new_tokens):
        if next_id == eos_id:
            break

        token_ids.append(next_id)
        generated_count += 1
        print(tokenizer.decode([next_id]), end="", flush=True)

        next_input = np.array([[next_id]], dtype=np.int64)
        logits, kv_cache = forward_pass(
            next_input, kv_cache=kv_cache, last_token_only=True
        )
        next_id = sample_next_token(
            logits[0, -1],
            token_ids,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )

    elapsed = time.perf_counter() - start_time
    tok_per_sec = generated_count / elapsed if elapsed > 0 else 0
    print(f"\n\n[{generated_count} tokens in {elapsed:.2f}s | {tok_per_sec:.2f} tok/s]")


if __name__ == "__main__":
    generate(
        "pub fn fibonacci(n: i32) -> i32 {\n    ",
        max_new_tokens=60,
        temperature=0.2,
        top_k=10,
        top_p=0.9,
        repetition_penalty=1.05,
    )