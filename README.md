# SmolLM2-135M Pure NumPy Inference Engine

A from-scratch, pure-NumPy inference engine for **SmolLM2-135M** running on CPU—no PyTorch, no Transformers, no inference frameworks. Built to understand every layer of modern LLM inference under the hood: tokenization, transformer math, KV caching, memory-layout optimization, sampling, and benchmarking.

---

## Features

- **From-scratch Transformer forward pass** (`float32`, pure NumPy):
  - RMSNorm
  - Rotary Position Embeddings (RoPE) with `past_len` offset
  - Grouped Query Attention (GQA: 9 query heads, 3 KV heads)
  - SwiGLU MLP
  - Tied LM head embeddings
- **Prefill + Decode KV Cache**:
  - $\mathcal{O}(1)$ per-token decode time instead of $\mathcal{O}(T^2)$ recomputation
  - Verified exact word-for-word output match against the uncached greedy baseline
- **CPU & Memory-Layout Optimizations**:
  - Pre-transposed, contiguous `float32` weight matrices (`LAYERS`) loaded once at startup
  - Precomputed RoPE `cos`/`sin` tables (`MAX_SEQ_LEN = 2048`)
  - `last_token_only=True` flag so prefill only projects the final token through the LM head (`576 × 49152`)
  - OpenBLAS thread tuning (`OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4`)
- **Full Sampling Stack**:
  - Greedy decoding fallback (`temperature <= 0`)
  - Temperature scaling
  - Top-k filtering (`np.partition`)
  - Top-p (nucleus) sampling
  - Repetition penalty

---

## Hardware & Environment

- **Machine:** HP EliteBook 840 G6 (CPU-only)
- **Precision:** `float32` (pure NumPy)
- **Threads:** `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4`

---

## Quick Start

### 1. Run Text Generation
```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 forward_pass.py

```

### 2. Run the Benchmark Suite

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 benchmark.py

```

### 3. Measure Total Process RSS (Linux)

```bash
/usr/bin/time -v env OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 benchmark.py 2>&1 | grep "Maximum resident"

```

---

## Benchmarks

### Optimization Progression (Decode Speed)

| Stage | Optimization | Time / Token | Throughput | Speedup vs. Uncached |
| --- | --- | --- | --- | --- |
| **1. Baseline (No Cache)** | Naive full-sequence recomputation | `1.7s` → `10.02s` *(Step 88)* | `~0.10 tok/s` | `1.0×` |
| **2. KV Cache (v1)** | Prefill + Decode, `.T` views & dict lookups | `1.7s – 2.0s` *(flat)* | `~0.55 tok/s` | `~5.5×` |
| **3. KV Cache (v2)** | Pre-transposed `LAYERS`, precomputed RoPE, `last_token_only`, `OPENBLAS_NUM_THREADS=4` | **`~0.27s – 0.30s`** | **`3.30 – 3.61 tok/s`** | **`~36×`** |

### Detailed Prefill vs. Decode Benchmark (`benchmark.py`)

Measured with `55` prompt tokens and `64` decoded tokens (`OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4`):

| Metric | Value |
| --- | --- |
| **Prompt tokens** | `55` |
| **Decoded tokens** | `64` |
| **Time-to-First-Token (TTFT)** | **`854.7 ms`** |
| **Prefill speed** | **`64.35 tok/s`** (`0.855s`) |
| **Decode speed** | **`2.79 tok/s`** (`22.972s`) |
| **Peak allocated RAM** *(excl. static weights)* | **`239.17 MB`** |

> **Why is prefill ~23× faster than decode?**
> Prefill is **compute-bound**: BLAS processes all 55 prompt tokens in a single matrix multiply, reading the ~540 MB of `float32` weights once. Decode is **memory-bandwidth-bound**: it generates 1 token per step, forcing the CPU to read all ~540 MB of weights from RAM 64 separate times.

---

## Sample Outputs

**Factual (`temperature=0.3, top_k=10, repetition_penalty=1.15`)**

> **Prompt:** `The capital of Nigeria is`
> **Output:** `the city of Lagos. It has a population of over 15 million people and it’s home to some of the world's most important oil reserves, including the Niger Delta region which contains`
> *(`40 tokens in 12.13s | 3.30 tok/s`)*

**Creative (`temperature=0.7, top_k=40, repetition_penalty=1.15`)**

> **Prompt:** `In the year 2050, a software engineer in Lagos built an AI from scratch that`
> **Output:** `could beat the best human players at Go. The game is not played on paper but over real-life stakes so no one can be held responsible for their actions and decisions. However today’s games are becoming more complex which means that they must learn how to adapt if you want them to win against computer opponents even faster than before. That is why it has become necessary for us to try`
> *(`80 tokens in 22.18s | 3.61 tok/s`)*

**Code (`temperature=0.2, top_k=10, top_p=0.9, repetition_penalty=1.05`)**

> **Prompt:** `pub fn fibonacci(n: i32) -> i32 {`
> **Output:** `return n * (fibonacci(n - 1) + fibonacci(n - 2))`
> *(`60 tokens in 17.37s | 3.45 tok/s`)*

---

## Comparing Against `llama.cpp`

To compare head-to-head on the same machine using `llama-bench` (`p=55`, `n=64`, `t=4`):

```bash
./llama-bench -m smollm2-135m-q8_0.gguf -t 4 -p 55 -n 64

```

*(Quantized `Q8_0`/`Q4_K_M` models shrink weights from ~540 MB down to ~70–138 MB and use hand-tuned SIMD kernels, eliminating Python overhead and memory-bandwidth bottlenecks.)*

---

## Project Structure

* `forward_pass.py` — Pure-NumPy SmolLM2-135M engine (KV cache, pre-transposed weights, sampling, `generate()`)
* `benchmark.py` — Measures TTFT, prefill tok/s, decode tok/s, and peak allocated RAM
* `load_model.py` — Loads weights from `model.safetensors`
* `test_tokenizer.py` — Tokenizer wrapper
* `smollm2_numpy_notes.md` — Engineering notes documenting each optimization stage

---

## Key Takeaways

1. **KV cache fixes speed, sampling fixes quality.** Caching eliminates redundant $\mathcal{O}(T^2)$ math while keeping outputs identical; temperature + top-k + top-p + repetition penalty break greedy repetition loops.
2. **Memory layout matters on CPU.** Pre-transposing weights into contiguous arrays and tuning OpenBLAS threads gave a bigger jump (~6×) than the initial KV cache alone.
3. **Pure NumPy `float32` is bandwidth-limited.** At 135M parameters (~540 MB), every decode step must stream the entire model from RAM.
