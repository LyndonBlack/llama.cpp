# Qwen3.5-4B-MTP CodeNeedle Benchmark Results

**Model:** Qwen3.5-4B-MTP-Q5_K_M.gguf (3.0 GB)
**Hardware:** RTX 3070 Ti 8GB
**Date:** 2026-05-16
**CodeNeedle:** http_server (11 functions, 20 target lines each) + jquery (16 functions, 20 target lines each)
**Tokenizer ratio:** ~4.3 chars/token

---

## Quick Summary

| Config | VRAM | Ctx | http_server | | | | jQuery | | | |
|--------|------|-----|-------------|-|-|-|--------|-|-|-|
| | (MiB) | | Score | Primary | Halluc | Bonus | Score | Primary | Halluc | Bonus |
| **1. Baseline** | 4837 | 4K | ⚠ N/A | N/A | N/A | N/A | ⚠ N/A | N/A | N/A | N/A |
| **2. Entropy only** | 4837 | 4K | ⚠ N/A | N/A | N/A | N/A | ⚠ N/A | N/A | N/A | N/A |
| **3. MTP only** | 5745 | 4K | ⚠ N/A | N/A | N/A | N/A | ⚠ N/A | N/A | N/A | N/A |
| **4. MTP+Entropy** | 5745 | 4K | ⚠ N/A | N/A | N/A | N/A | ⚠ N/A | N/A | N/A | N/A |
| **5. MTP+Entropy** | **7784** | **160K** | 💥 OOM | — | — | — | — | — | — | — |
| **6. Baseline** | 7206 | **200K** | 9/11 ✅ | 167/220 | 55 | 128 | 8/16 ✅ | 173/320 | 1772 | 251 |

### Legend
- ⚠ = All prompts exceeded context size (~12K tokens needed, only 4K available)
- 💥 = Server OOM crash during inference
- ✅ = Successfully completed

---

## Config Details

### Config 1: Baseline — ctx 4096 (no MTP, no entropy)
- **VRAM:** 4837 MiB (59% of 8192)
- **CodeNeedle:** Failed — pre-flight probe uses full source file (50-286K chars), which exceeds 4K context. Also, `--skip-preflight` individual prompts still need ~11.7K tokens, exceeding 4K. All 11 http_server and 16 jquery queries return HTTP 400 (context too small).
- **Conclusion:** 4K ctx is fundamentally too small for CodeNeedle corpora. Minimum viable ctx for http_server is ~12K tokens.

### Config 2: Entropy only — ctx 4096 (entropy-prune-ratio 2.0)
- **VRAM:** 4837 MiB (same as baseline — entropy profile adds negligible overhead)
- **CodeNeedle:** Same failure as Config 1 (4K ctx too small for any prompt).

### Config 3: MTP only — ctx 4096 (spec-type draft-mtp, spec-draft-n-max 2)
- **VRAM:** 5745 MiB (MTP adds ~908 MiB for draft model + checkpoint state)
- **CodeNeedle:** Same failure as Config 1.

### Config 4: MTP + Entropy — ctx 4096
- **VRAM:** 5745 MiB (same as MTP only — entropy adds negligible VRAM)
- **CodeNeedle:** Same failure as Config 1.

### Config 5: MTP + Entropy — ctx 160000 💥
- **VRAM:** 7784 MiB (95% of 8192 — extremely tight)
- **Server startup:** Successful (loaded model, listening on port 8080)
- **CodeNeedle:** Server crashed on first inference request (OOM during flash attention with MTP enabled). Connection refused (Errno 111). Long context (160K) + MTP draft heads exceed available VRAM on 8GB GPU.
- **Kernel crash backtrace:** `ggml_cuda_pool_vmm::alloc` → CUDA OOM in flash attention kernel (`launch_fattn<256, 16, 4>`)

### Config 6: Baseline — ctx 200000 ✅
- **VRAM:** 7206 MiB (88% of 8192)
- **http_server: 9/11 passed** — Good quality. Failed on `send_head` (0/20 — output CGI-specific code instead of base class) and `translate_path` (7/20 — stopped after docstring). 55 total hallucinated lines (mostly from `parse_request` which generated 51 hallucinated lines). 128 bonus lines matched (model produced additional correct code beyond the needle).
- **jQuery: 8/16 passed** — Mixed results. Simple/short functions (DOMEval, dataAttr) scored perfectly. Complex functions (defaultPrefilter, parseHTML, init, domManip) failed badly — the model generated large amounts of wrong code (e.g., 548 hallucinated lines for defaultPrefilter, 568 for parseHTML). Some functions (then, done) generated the Deferred pattern code instead of their actual implementation.

---

## Key Observations

1. **4K context is unusable for CodeNeedle** — The minimum prompt (50K chars = ~12K tokens) exceeds 4K ctx. If you need 4K ctx benchmarks, use a smaller corpus or synthetic needles.

2. **MTP adds ~900 MiB VRAM overhead** — Makes long context impossible on 8GB GPU. 160K ctx + MTP = 7784 MiB (95%), which OOMs during inference.

3. **Entropy pruning adds negligible VRAM** — ~0 MiB overhead in all configs.

4. **200K ctx without MTP fits comfortably** — 7206 MiB (88%) leaves ~1 GB headroom. This is the viable long-config configuration on 8GB.

5. **Model hallucinates heavily on complex jQuery functions** — Qwen3.5-4B-MTP generates plausible-looking but incorrect JavaScript (e.g., `defaultPrefilter` generates `find` + `createCache` + `markFunction` etc. instead). This is likely a distillation artifact from the MTP training or the small 4B parameter count. Smaller models tend to "over-generate" on CodeNeedle tasks.

6. **Model cap on output tokens** — With `--max-tokens 6000`, the model hit its generation limit on several complex functions, producing partial correct output followed by truncation.

---

## Raw Logs

All output is saved in the `qwen35-4b-codeneedle/` directory:
- `01-baseline-4k/` — Config 1 logs
- `02-entropy-only-4k/` — Config 2 logs
- `03-mtp-only-4k/` — Config 3 logs
- `04-mtp-entropy-4k/` — Config 4 logs
- `05-mtp-entropy-160k/` — Config 5 logs (OOM)
- `06-baseline-200k/` — Config 6 logs (successful)
- `vram_summary.txt` — VRAM measurements for all configs
- `06-baseline-200k-http_result.json` — http_server results JSON
- `06-baseline-200k-jquery_result.json` — jQuery results JSON
- `05-mtp-entropy-160k-http_result.json` — OOM error result JSON
