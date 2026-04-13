# BITSAT solution generation — product approach

How we go from **curated question bank + figures** to **print-ready solution PDFs**, without implementation detail. For stakeholders (product, ops, content).

---

## Models we use (default stack)

| Role | Model family | What it does |
| --- | --- | --- |
| **Question understanding & solving** | **Google Gemini** (Flash variants, e.g. 2.5 Flash or 3 Flash Preview—configurable) | Reads the **question text and images** (structures, graphs, diagrams), applies subject-specific instructions, and writes the **solution content** in math-ready form. |
| **Layout / typesetting polish** | **DeepSeek** | Takes the Gemini-written solution and **only** improves how it is laid out for PDF (line breaks, display equations, spacing). It is **not** asked to change chemistry, physics, math, or the chosen option. |

DeepSeek is often called through **OpenRouter** (or another host) for billing and availability; product-wise, think **Gemini = solve**, **DeepSeek = format**.

---

## What we’re building

- **Input:** Structured question file (stem, four options, optional images) plus an image folder. Official answer keys exist in the bank for QA; the **solver is not shown the key** during generation.
- **Output:** A single PDF that looks like a **student-facing answer key**: question → options → short **Solution** section, continuous pages (not one question per page), readable math, modest figure sizes, no heavy boxes around every block.

---

## Design principles

| Principle | What it means for users |
| --- | --- |
| **Correctness first** | The model is instructed like an expert JEE/BITSAT tutor; accuracy matters more than padding. |
| **Subject-aware** | Questions are classified as **physics, chemistry, or math** so instructions can emphasize typical pitfalls in that subject (without running three separate products). |
| **Two-step intelligence** | **Gemini** **solves** (reasoning + first-pass layout); **DeepSeek** **formats** (typography only). The format step must not change facts or the chosen option. |
| **Compile-safe** | Every solution is checked by actually **building a page** of math; if it fails, we **retry that question once** instead of regenerating the whole batch. |
| **Efficient operations** | Questions can be processed **in parallel**; successful outputs can be **reused** so fixes target only what broke (saves time and API cost). |

---

## End-to-end flow

```mermaid
flowchart LR
  subgraph inputs
    Q[Question bank text]
    F[Figure assets]
  end
  subgraph each_question
    A[Parse question + options + images]
    B[Pick subject: physics / chem / math]
    C[Gemini — solve question + images]
    D[DeepSeek — format LaTeX only]
    E[Cleanup rules — deterministic]
    V[PDF compile check]
    R{Retry once if fail?}
  end
  subgraph outputs
    D1[Per-question solution draft]
    P[Final PDF]
  end
  Q --> A
  F --> A
  A --> B --> C --> D --> E --> V
  V -->|fail| R --> C
  V -->|pass| D1
  D1 --> P
```

**Per question:** **Gemini** solve → **DeepSeek** format → cleanup → validate → (optional one retry of solve+format) → store draft → merge into final PDF.

---

## Stage 1 — Solve (**Gemini**)

**Job:** Read the question and **any diagrams or structures** (multimodal), then produce a **concise, exam-style** solution.

**Instructions style:**

- **Shared rules for all subjects:** Output is math-typesetting friendly; refer to options as (a)–(d); no “Answer: (2)” lines at the end; no duplicate question images inside the solution text.
- **Subject add-ons:** Short guardrails—e.g. organic multi-step counting, thermodynamics “state vs path,” series/convergence checks—plus tiny worked patterns so tone stays consistent.

**Model settings:** Low randomness so answers are stable run-to-run where possible. **API retries** handle temporary outages (e.g. rate limits).

**Optional alternate path:** Same text instructions through a different API provider **without** sending images—cheaper or simpler to wire, but **weaker for image-heavy questions** (structures, graphs, circuits).

---

## Stage 2 — Format (**DeepSeek**)

**Job:** **Typography and structure only**—not a second opinion on chemistry or physics. This step **starts from Gemini’s solution** and must not rewrite the reasoning or answer.

**Must preserve:** All equations, formulas, reasoning order, TRUE/FALSE judgments, and the **final option**.

**May improve:** Line breaks, multi-line equations, spacing between sections, fixing broken typesetting commands, sensible image widths if the solver inserted any.

This is what keeps the PDF **readable and “production shaped”** without asking the main model to be both genius and typesetter in one pass.

---

## Deterministic cleanup (no AI)

After either model stage, fixed rules run every time—for example: turn stray markdown-style bold into proper typesetting commands, strip junk preambles, remove references to missing image files, normalize odd Unicode characters that break PDF engines, drop boxed “final answer” clutter we don’t want in the layout.

Same cleanup runs when **reusing** a previously saved solution so older drafts stay consistent with current layout rules.

---

## Quality gate — compile validation

Each solution fragment is dropped into a **minimal test document** and sent through the same PDF engine as the final book. If the build fails, we **repeat Gemini solve + DeepSeek format + cleanup once for that question only**. Other questions are left untouched.

**Important:** This catches **typesetting and syntax** problems, not **factual** mistakes. Factual QA still uses answer keys, spot checks, or future automated checks.

---

## Final PDF assembly

- One document stitches **question block** (stem, options in a simple grid) then **Solution** with slightly stronger heading hierarchy and comfortable spacing.
- **No forced page break** after each question—flows like a workbook.
- Decorative “boxes” around questions/answers are turned off so the page doesn’t look like a form template.

---

## Prompt philosophy (for content / ML stakeholders)

| Step | Model | Voice | Purpose |
| --- | --- | --- | --- |
| **Solve** | **Gemini** | Expert tutor + short checklists + subject examples | Right reasoning, JEE/BITSAT density, fewer known failure modes. |
| **Format** | **DeepSeek** | Strict editor: “do not change meaning” | Professional layout without hallucinating new steps. |

---

## Operations: speed and cost (conceptual)

- **Parallelism:** Many questions run at once; wall-clock time scales with batch size and slowest question, not strictly with total count.
- **Reuse:** If a draft already exists and nothing needs to change, we can **skip new API calls** for that item and only refresh layout cleanup.
- **Surgical retry:** Regenerate **only** failed or invalid items instead of the full set.
- **Cost drivers:** **Gemini** (solve, especially with images), **DeepSeek** (format pass), output length, and whether formatting runs every time. Exact token accounting should come from **API billing dashboards** unless we add explicit usage logging later.

---

## Known limitations (honest scope)

- **Subject guess** is from keywords, not a human curator—odd or image-only stems might get a slightly wrong “subject mode” (shared rules still help).
- **Validation ≠ truth**—a wrong but valid-looking proof still compiles.
- Some items in the bank may have **empty text** (placeholder-only); those cannot be solved meaningfully until content is fixed.
- **Model choice** trades off quality, speed, price, and preview stability; see separate model comparison note if you need vendor pricing and benchmark notes.

---

## Summary for product

We treat solution PDFs as a **two-model pipeline**: **Gemini** solves each question (including figures), **DeepSeek** formats the result for PDF; plus **subject-tuned instructions**, **automated PDF compile checks with per-question retry**, and **reuse-friendly batching** so the product can scale content generation without paying to redo work that already succeeded.

---

*Document purpose: share approach with product and partners. Engineering implementation is intentionally omitted.*
