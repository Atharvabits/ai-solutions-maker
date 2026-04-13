# Gemini model comparison: 2.5 Flash vs 3 Flash Preview vs 3.1 Flash-Lite Preview

This note compares the three models used in `generate_selected_solutions.py` for **BITSAT solution generation** (multimodal solve step), in the context of the benchmark set **Q39, Q47, Q86, Q91, Q134, Q135** under the same prompts and post-processing (including the shared **DeepSeek formatter** pass when enabled).

**Primary references**

- [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing) (Google AI for Developers) — figures below are **Standard paid tier, per 1M tokens (USD)** for **text / image / video** input unless noted.
- Local artifacts: `bitsat/solution_gemini/run_all_models/<model-folder>/q*.tex` and corresponding PDFs.

---

## 1. Models and roles

| Model ID | Folder (this repo) | Role in pipeline |
| --- | --- | --- |
| `gemini-2.5-flash` | `run_all_models/2.5-flash` | Multimodal **solve** (question + images + subject-specific system prompt). |
| `gemini-3-flash-preview` | `run_all_models/3-flash-preview` | Same as above. Preview: behavior and limits may change. |
| `gemini-3.1-flash-lite-preview` | `run_all_models/3.1-flash-lite` | Same as above; optimized for cost and throughput. Preview. |

The script does **not** currently log `usage_metadata` from the Gemini API, so **exact token counts per run** are not stored in the repository. For budgeting, use the API dashboard or extend the script to print `response.usage_metadata`.

---

## 2. Official list price (Standard paid)

| Model | Input (per 1M tokens) | Output (per 1M tokens) |
| --- | ---: | ---: |
| **Gemini 2.5 Flash** | $0.30 | $2.50 |
| **Gemini 3 Flash Preview** | $0.50 | $3.00 |
| **Gemini 3.1 Flash-Lite Preview** | $0.25 | $1.50 |

Notes from Google’s pricing page:

- **Output price includes thinking tokens** where applicable (e.g. 2.5 Flash hybrid reasoning).
- **Audio** input is priced higher on these models; BITSAT solve calls here are **text + images**, so the text/image/video column applies.
- **Batch** and **Flex** tiers offer lower per-token rates if you batch jobs or use those modes.

---

## 3. Cost comparison (illustrative, solve step only)

Assume **six** solve calls with **similar** input size each (long subject-aware system prompt + question block + image tokens). Output length **differs by model** (see §5).

**Hypothetical tokens per solve call** (order-of-magnitude only):

- Input ≈ **2.5k–4k** tokens (prompt + question + multimodal image accounting).
- Output ≈ **0.8k–2k** tokens (JEE-style concise solutions; longer prose pushes this up).

**Example:** 6 × **3,000** input + 6 × **1,200** output = **18,000** in + **7,200** out.

| Model | Estimated solve cost (example above) |
| --- | ---: |
| 2.5 Flash | $0.30×0.018 + $2.50×0.0072 ≈ **$0.023** |
| 3 Flash Preview | $0.50×0.018 + $3.00×0.0072 ≈ **$0.031** |
| 3.1 Flash-Lite Preview | $0.25×0.018 + $1.50×0.0072 ≈ **$0.016** |

If **2.5 Flash** emits **~1.5×** more output tokens than 3 Flash Preview on the same questions (consistent with longer `.tex` in this benchmark), increase its output term accordingly (e.g. 10,800 out → about **$0.031** for the same input), which can **narrow or reverse** the gap vs 3 Flash Preview depending on actual usage.

**Formatter (DeepSeek via OpenRouter)** is **unchanged** across these three runs if you use the same formatter model; its cost is **not** included in the table above.

---

## 4. Tokens: what to measure in production

| Quantity | How to obtain |
| --- | --- |
| **Input tokens** | Gemini response `usage_metadata.prompt_token_count` (or equivalent in your client). Include image/tokenization as reported by the API. |
| **Output tokens** | `usage_metadata.candidates_token_count` / total output tokens (includes thinking if billed as output per pricing notes). |
| **Per-question cost** | Sum over solve + format steps; cache hits (`--reuse-existing`) skip solve and save tokens. |

**Proxy used in this repo (rough):** total byte size of formatted `q*.tex` under `run_all_models/` (output verbosity after formatter):

| Run folder | Total `q*.tex` bytes (6 questions) |
| --- | ---: |
| `2.5-flash` | ~18.8k |
| `3-flash-preview` | ~12.0k |
| `3.1-flash-lite` | ~11.4k |

Lower byte count usually correlates with **fewer output tokens** from the solve step *before* formatting, but the formatter also rewrites length, so treat this as a **coarse** indicator.

---

## 5. Quality of solutions (benchmark Q39, Q47, Q86, Q91, Q134, Q135)

### 5.1 Answer alignment with `bitsat.txt` keys

Official keys from `bitsat/bitsat.txt` for this set:

| Q | Key |
| --- | --- |
| 39 | (b) |
| 47 | (c) |
| 86 | (a) |
| 91 | (b) |
| 134 | (c) |
| 135 | (b) |

On manual review of the generated PDFs / `.tex` for this benchmark, **all three models** produced reasoning consistent with these keys for the **multimodal / reasoning-heavy** items (including **Q86** terpinen-4-ol: chirality, Baeyer, HBr, ozonolysis). Differences are mostly **presentation, length, and occasional imprecise wording** in ring/atom labels, not the final option.

### 5.2 Qualitative trade-offs

| Dimension | Gemini 2.5 Flash | Gemini 3 Flash Preview | Gemini 3.1 Flash-Lite Preview |
| --- | --- | --- | --- |
| **Verbosity** | Tends toward **longer** explanations and step lists (larger `.tex`). | **Balanced**; structured steps, moderate length. | **Shortest** prose; still covers key steps. |
| **Structure** | Clear but can be **over-detailed** for “answer key” style. | Good **sectioning** (e.g. labeled steps). | Compact; good for **high volume** if brevity is desired. |
| **Risk of subtle errors** | Lower than ultra-cheap tiers on tricky OChem/physics if given room to reason; **thinking** may add output cost. | Strong **multimodal** coherence; watch for **small labeling slips** in dense structures (verify against figure). | Fast and cheap; **slightly higher** risk of skipping a justification step; fine when prompts are strong. |
| **Preview / stability** | **Stable** model id (`gemini-2.5-flash`). | **Preview** — quotas and behavior may change. | **Preview** — same caveat. |
| **Availability** | Generally reliable. | Occasionally **high demand** (503) reported in past runs; retries/`--regenerate` help. | Can also hit rate limits; **lite** tier is meant for scale. |

### 5.3 Practical recommendation

- **Best default for “quality + structure”** on this BITSAT workflow: **Gemini 3 Flash Preview** (subject prompts + validation in `generate_selected_solutions.py`).
- **Best default for cost at scale** with acceptable quality: **Gemini 3.1 Flash-Lite Preview** — lowest list price and shortest outputs in this benchmark.
- **Gemini 2.5 Flash** remains a **solid, stable** choice; weigh **higher output volume** (and possible thinking tokens) against **slightly lower** input price vs 3 Flash Preview.

---

## 6. Speed (empirical, high level)

End-to-end time depends on **parallel workers**, **formatter latency**, **retries**, and **API load**. Prior full-pipeline tests on this six-question set with parallel workers were on the order of **~2–3 minutes** for 3 Flash Preview including format and PDF build; **2.5 Flash** can be slower when solutions are longer (more tokens to generate and format). **3.1 Flash-Lite** is typically **fastest** per call when the API is healthy.

For reproducible speed numbers, log wall time per question in the script and average over N runs.

---

## 7. Summary table

| Model | Input $/1M | Output $/1M | Typical output length (this benchmark) | Quality (subjective) | Best for |
| --- | ---: | ---: | --- | --- | --- |
| **2.5 Flash** | 0.30 | 2.50 | Longest | Strong, verbose | Stable ID, hybrid reasoning |
| **3 Flash Preview** | 0.50 | 3.00 | Medium | **Strong / balanced** | **Default** quality-first |
| **3.1 Flash-Lite Preview** | 0.25 | 1.50 | Shortest | Good, concise | **Cost / volume** |

---

*Generated for the python_project BITSAT pipeline. Update pricing from the official page if Google changes rates.*
