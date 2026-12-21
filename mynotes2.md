# SmolLM2-135M Pure NumPy Engine — Stage 2 Notes
**Topic:** KV Cache, Weight Pre-Transposition, Sampling & Performance Benchmarks  
**Hardware:** HP EliteBook 840 G6 (CPU-only, float32, pure NumPy)  
**Environment:** `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4`

---

## 1. The Bottleneck (Before Optimizations)
Without a KV cache, autoregressive generation recomputes the entire sequence on every step ($\mathcal{O}(T^2)$):
- By Step 90 (`T = 94`), the model processed all 94 tokens through 30 layers just to predict token #95.
- Per-token time degraded from `~1.7s` (Step 2) to **`10.019s`** (Step 88).

---

## 2. What We Built

### A. Prefill + Decode KV Cache (Fixes Speed)
Split generation into two phases:
1. **Prefill (runs once):** Pass the full prompt `(1, T_prompt)` through the model and store each layer's `(K, V)` tensors in `kv_cache`.
2. **Decode (runs 1 token at a time):** Pass only the newest token `(1, 1)` on each step:
   - **RoPE Position Offset:** Slice `cos` and `sin` at `past_len:total_len` so the new token keeps its true position in the sequence (e.g., 5, 6, 7... instead of 0).
   - **Cache Concatenation:** Compute `k`, `v` for the 1 new token and append along `axis=2`: `np.concatenate([k_past, k], axis=2)`.
   - **No Causal Mask Needed in Decode:** Because `T == 1`, the newest token automatically attends to all cached tokens.

**Sanity Check Passed:** Output with KV cache + greedy `np.argmax` matched the uncached run **word-for-word**:
> *"The capital of Nigeria is Abuja. It is the largest city in the country and the second largest in Africa. It is the second largest city in Africa after Lagos."*

This proved the KV cache only changes **speed**, not the math.

### B. Pre-Transposed Weights & Startup Precomputation
In the first KV cache run, per-token time stayed flat at `~1.7s–2.0s` because every step still performed:
- String formatting + dict lookups (`get_w(...)`) inside the 30-layer loop
- Non-contiguous `.T` views on every matrix multiply
- Recomputing `precompute_rope(total_len)` every step
- Computing full LM head logits for every prompt token during prefill

**Fixes applied:**
- Pre-transposed all linear weights once at startup with `np.ascontiguousarray(..., dtype=np.float32)` inside a flat `LAYERS` list.
- Precomputed `COS_ALL, SIN_ALL` once up to `MAX_SEQ_LEN = 2048`.
- Added `last_token_only=True` so the LM head (`x @ W_EMB_T`, shape `576 x 49152`) only computes logits for the last token.
- Tuned OpenBLAS threads: `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4`.

### C. Sampling Strategy (Fixes Repetition Loops)
Replaced greedy `np.argmax` with `sample_next_token()`:
1. **Repetition Penalty (`1.15`):** Divides positive logits (and multiplies negative logits) for any token already in `token_ids`.
2. **Temperature (`0.3` factual / `0.7` creative):** Controls sharpness of the probability distribution.
3. **Top-k Filtering (`10` factual / `40` creative):** Keeps only the top `k` tokens and sets the rest to `-inf`.
4. **Softmax + Weighted Draw:** `np.random.choice(len(probs), p=probs)`.

---

## 3. Benchmark Results

| Stage | Optimization | Time / Token | Throughput | Notes |
|---|---|---|---|---|
| **1. Baseline (No Cache)** | Naive full-sequence recomputation | `1.7s` → **`10.02s`** *(Step 88)* | `~0.10 tok/s` | $\mathcal{O}(T^2)$ slowdown as `T` grows |
| **2. KV Cache (v1)** | Prefill + Decode, `.T` & dict lookups | **`1.7s – 2.0s`** *(flat)* | `~0.55 tok/s` | $\mathcal{O}(1)$ per-step time; exact same output |
| **3. KV Cache (v2)** | Pre-transposed `LAYERS`, precomputed RoPE, `last_token_only`, `OPENBLAS_NUM_THREADS=4` | **`~0.30s`** | **`3.30 tok/s`** | Factual prompt (`40 tokens in 12.13s`) |
| **4. KV Cache (v2) + Creative Prompt** | Same optimized engine (`temp=0.7, top_k=40`) | **`~0.27s`** | **`3.61 tok/s`** | Story prompt (`80 tokens in 22.18s`) |

**Total Speedup:** **~6× faster** than KV Cache v1, and **~36× faster** than the uncached run at Step 88.

---

## 4. Key Sample Outputs

### Factual Test (`temp=0.3, top_k=10, rep_penalty=1.15`)
> **Prompt:** `The capital of Nigeria is`  
> **Output:** `the city of Lagos. It has a population of over 15 million people and it’s home to some of the world's most important oil reserves, including the Niger Delta region which contains`  
> *(40 tokens in 12.13s | 3.30 tok/s — smooth text, no loops; classic 135M base-model quirk picking Lagos over Abuja)*

### Creative Test (`temp=0.7, top_k=40, rep_penalty=1.15`)
> **Prompt:** `In the year 2050, a software engineer in Lagos built an AI from scratch that`  
> **Output:** `could beat the best human players at Go. The game is not played on paper but over real-life stakes so no one can be held responsible for their actions and decisions. However today’s games are becoming more complex which means that they must learn how to adapt if you want them to win against computer opponents even faster than before. That is why it has become necessary for us to try`  
> *(80 tokens in 22.18s | 3.61 tok/s)*

---

## 5. Key Takeaways
- **KV cache = Speed.** It eliminates redundant math and keeps decode time flat.
- **Sampling = Quality.** Temperature + top-k + repetition penalty breaks greedy repetition loops.
- **Memory layout matters on CPU.** Pre-transposing weights into contiguous arrays and setting `OPENBLAS_NUM_THREADS=4` gave a bigger jump than the first KV cache alone.
- **Why pure NumPy float32 tops out around ~3–4 tok/s:** Every token still reads all 135M float32 weights (~540 MB) from RAM. Going much faster requires quantization (INT8/INT4).

---

## 6. Next Steps (Optional)
- [ ] Wrap `generate()` in an interactive CLI loop.
- [ ] Experiment with **INT8 weight quantization** in pure NumPy to shrink memory bandwidth by 4×.
- [ ] Test code completion prompts (`def fibonacci(n):\n    `).