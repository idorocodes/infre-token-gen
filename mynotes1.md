# Building SmolLM2-135M Inference in Pure NumPy — Student Notes

## 1. Loading Weights & Fixing the First Bug
When calling `get_w(...)` inside `forward_pass.py`, I hit a `KeyError`:

```text
KeyError: 'smollm2-135m/model.embed_tokens.weight'
```

**Lesson learned:**  
- `load_file("smollm2-135m/model.safetensors")` in `load_model.py` uses the **folder path** to open the file from disk.
- Once loaded into memory, the dictionary keys inside `safetensors` do **not** include the folder name.
- Fix: change `"smollm2-135m/model.embed_tokens.weight"` → `"model.embed_tokens.weight"`.

Once fixed, the first forward pass worked:
```text
Logits shape: (1, 4, 49152)
Predicted next token ID: 30
```
- `1` = batch size (`B = 1`)
- `4` = sequence length / prompt tokens (`T = 4`)
- `49152` = vocabulary size (`V = 49,152` raw scores/logits per position)

---

## 2. Tokenization & Real English Prompts
Using the `tokenizers` library with `smollm2-135m/tokenizer.json`, I converted real text into token IDs and decoded the generated tokens back to English.

### Quirks I Discovered:
1. **Trailing spaces matter (`'Ġ'` / ID `216`):**
   - `"The capital of Nigeria is "` (with a trailing space) tokenized to:
     `['The', 'Ġcapital', 'Ġof', 'ĠNigeria', 'Ġis', 'Ġ']` (`[504, 3575, 282, 15505, 314, 216]`)
     → Model got thrown off and guessed `"100 miles from the sea."`
   - `"The capital of Nigeria is"` (no trailing space) tokenized to:
     `['The', 'Ġcapital', 'Ġof', 'ĠNigeria', 'Ġis']` (`[504, 3575, 282, 15505, 314]`)
     → Model immediately predicted **`" Abuja."`**

2. **Subword tokenization (Byte-Pair Encoding):**
   - Common words like `" Nigeria"` or `" capital"` have a single token ID.
   - Rarer words like `"Abuja"` and `"Lagos"` are split into pieces:
     - Step 1: **`" Abu"`** → Step 2: **`"ja"`** → Step 3: **`"."`**
     - Step 28: **`" Lag"`** → Step 29: **`"os"`** → Step 30: **`"."`**

3. **How the model "remembers":**
   - There is no separate memory variable.
   - Each step appends the newly predicted token to `token_ids` and feeds the **entire growing list** back into `forward_pass()`.
   - So when `" Abu"` is added to the prompt, the attention layers see `"The capital of Nigeria is Abu"` and predict **`"ja"`** next.
   - SmolLM2's full context window is `8,192` tokens.

---

## 3. Stopping the Generation Loop
Instead of blindly stopping after `10` tokens, real LLM loops use two rules:
1. **EOS token (`<|endoftext|>`):** Stop naturally if `next_id == eos_id`.
2. **Safety cap (`max_new_tokens`):** Prevents infinite loops (especially on small base models that rarely emit EOS on their own).

---

## 4. Verifying Math Against Hugging Face `transformers`
Created `verify_logits.py` to run the exact same `input_ids` for `"The capital of Nigeria is"` through both Hugging Face PyTorch (`float32`, `eval()`) and my pure NumPy engine.

```text
HF shape:    (1, 5, 49152)
NumPy shape: (1, 5, 49152)
Max diff:    0.0001270575479983549
Mean diff:   1.763082079683347e-05
HF next token:    22330 -> ' Abu'
NumPy next token: 22330 -> ' Abu'
All close (atol=1e-3)? True
```

**Result:** 100% mathematically verified. Tiny `~1.27e-4` differences are just normal floating-point rounding between NumPy and PyTorch BLAS.

---

## 5. Timing & Performance Benchmark (Without KV Cache)
Added `time.perf_counter()` around each step of the generation loop. Tested on an HP EliteBook 840 G6 (CPU-only, `float32`, pure NumPy):

| Step | Input Shape `(B, T)` | Time per Token | Output Token |
| :--- | :--- | :--- | :--- |
| Step 1 | `(1, 5)` | `5.173s` | `' Abu'` *(cold start)* |
| Step 2 | `(1, 6)` | `1.749s` | `'ja'` |
| Step 20 | `(1, 24)` | `2.040s` | `' is'` |
| Step 50 | `(1, 54)` | `5.125s` | `' is'` |
| Step 88 | `(1, 92)` | `10.019s` | `' after'` *(~6x slower than Step 2!)* |

**Why it got slower:**  
Without a KV cache, every single step recomputes all previous tokens from scratch ($\mathcal{O}(T^2)$ wasted work).

---

## 6. Two Real-World LLM Problems I Observed
1. **Quality — Repetition Loops:**
   - Using greedy decoding (`np.argmax`) always picks the #1 highest-scoring token.
   - Once the model started writing `"It is the largest city in the country and..."`, it locked into a loop until `Ctrl+C`.
   - **Next fix:** Temperature + Top-k sampling (and a repetition penalty).

2. **Speed — Recomputing Past Tokens:**
   - By Step 90 (`T = 94`), the engine pushed 94 tokens through all 30 layers just to get 1 new token.
   - **Next fix:** Implement a **KV Cache** so each step only processes `(1, 1)` (the single new token).