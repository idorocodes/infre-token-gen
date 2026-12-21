import time
import tracemalloc
import numpy as np
from test_tokenizer import compiled as tokenizer
from forward_pass import forward_pass, sample_next_token


def run_benchmark(
    prompt, max_new_tokens=64, temperature=0.3, top_k=10, top_p=0.9, repetition_penalty=1.15
):
    encoded = tokenizer.encode(prompt)
    token_ids = list(encoded.ids)
    n_prompt = len(token_ids)

    # Start peak memory tracking (Python/NumPy allocations after model load)
    tracemalloc.start()
    tracemalloc.reset_peak()

    # --- PREFILL (TTFT) ---
    t0 = time.perf_counter()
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
    t_prefill = time.perf_counter() - t0
    ttft = t_prefill  # Time-To-First-Token

    # --- DECODE ---
    t_decode_start = time.perf_counter()
    generated = 0
    for _ in range(max_new_tokens):
        token_ids.append(next_id)
        generated += 1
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
    t_decode = time.perf_counter() - t_decode_start

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    prefill_tps = n_prompt / t_prefill if t_prefill > 0 else 0
    decode_tps = generated / t_decode if t_decode > 0 else 0

    print("=== Pure NumPy SmolLM2-135M Benchmark ===")
    print(f"Prompt tokens:   {n_prompt}")
    print(f"Decoded tokens:  {generated}")
    print(f"TTFT:            {ttft * 1000:.1f} ms")
    print(f"Prefill speed:   {prefill_tps:.2f} tok/s  ({t_prefill:.3f}s)")
    print(f"Decode speed:    {decode_tps:.2f} tok/s  ({t_decode:.3f}s)")
    print(f"Peak alloc RAM:  {peak_bytes / (1024 ** 2):.2f} MB (excluding static weights)")


if __name__ == "__main__":
    # Use a ~64-token prompt so prefill isn't skewed by tiny overhead
    prompt = (
        "In computer science, inference optimization for transformer language models "
        "requires reducing redundant computation via a key-value cache and optimizing "
        "memory bandwidth usage through contiguous weight layouts, quantization, and "
        "cache-friendly matrix multiplications across CPU threads. When running on a "
        "laptop processor without a dedicated GPU,"
    )
    run_benchmark(prompt, max_new_tokens=64)