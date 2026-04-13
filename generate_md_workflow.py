#!/usr/bin/env python3
"""
Standalone script that follows v2-math-solution-workflow.md *verbatim*.

Stage 1 — Gemini : solve (the .md file is the system prompt, word-for-word)
Stage 2 — OpenRouter / DeepSeek : shorten + fix LaTeX
Stage 3 — pdflatex : compile PDF

Reads ONLY bitsat_questions_only.txt (no bank solutions, no answer keys).

Usage:
  python generate_md_workflow.py \
      --workflow /Users/shadab/Downloads/v2-math-solution-workflow.md \
      --questions-txt bitsat/bitsat_final/bitsat_questions_only.txt \
      --questions 1 2 3 4 5 \
      --out-dir bitsat/bitsat_final/solution_md_workflow_pdf \
      --out-name bitsat_md_workflow
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


# ── env ───────────────────────────────────────────────────────────────────────
def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(Path(__file__).resolve().parent / ".env", override=False)

_load_dotenv()

from google import genai
from google.genai import types
import openai


# ── thread-local Gemini client ────────────────────────────────────────────────
_tls = threading.local()

def _gemini_client(api_key: str) -> genai.Client:
    c = getattr(_tls, "gclient", None)
    if c is None:
        c = genai.Client(api_key=api_key)
        _tls.gclient = c
    return c


# ── parse questions ──────────────────────────────────────────────────────────
def parse_blocks(raw: str) -> list[str]:
    return [m.group(1).strip() for m in re.finditer(r"\[START\](.*?)\[END\]", raw, re.DOTALL)]


def parse_question(block: str) -> dict[str, Any] | None:
    qm = re.search(r"Question\s*\[(\d+)\]", block)
    if not qm:
        return None
    n = int(qm.group(1))
    matches = list(re.finditer(r"\[option\s*([1-4])\]", block, re.I))
    stem = block[: matches[0].start()].strip() if matches else block
    stem = re.sub(r"^Question\s*\[\d+\]\s*\[singlecorrect\]\s*\n?", "", stem, flags=re.M).strip()
    opts: list[str] = []
    if matches:
        for i in range(len(matches)):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(block)
            opts.append(block[matches[i].end() : end].strip())
    while len(opts) < 4:
        opts.append("")
    return {"n": n, "stem": stem, "options": opts[:4], "block": block}


# ── Stage 1: Gemini solve ────────────────────────────────────────────────────
OUTPUT_RULES = r"""

## CRITICAL — LaTeX output rules (for PDF pipeline — STRICTLY enforced)

### Format
- Output a **pure LaTeX fragment** only. No \documentclass, no preamble, no \begin{document}.
- NO markdown syntax (no ** or *, no ### headings). Use \textbf{} for bold, \textit{} for italic.
- Refer to options as (a), (b), (c), (d) — never [option 1].
- Use $...$ for inline math.
- For display math use ONLY \begin{align*}...\end{align*}.
- ABSOLUTELY NEVER use $$ ... $$ — it centers output and breaks left-alignment.
- ABSOLUTELY NEVER use \[ ... \] — it can also center output.
- ALL displayed equations MUST use \begin{align*}...\end{align*}. No exceptions.
- Use \frac{}{} for fractions always.
- Do NOT use \includegraphics.
- **Page flow (PDF layout):** NEVER insert \newpage, \clearpage, \pagebreak, \vfill, or empty \bigskip chains between sections. The master document prints **Solution** then your fragment immediately; forced vertical glue or manual breaks can strand the word "Solution" alone at the bottom of a page with a huge blank gap before the math. Keep sections contiguous with only \medskip between emoji blocks as specified.

### MANDATORY 5-SECTION STRUCTURE — EVERY SOLUTION MUST HAVE ALL 5 SECTIONS
Your solution MUST contain exactly these 5 sections in this order, each with a bespoke heading:

1. 🧠 — The "Aha!" Moment (pattern recognition, decode the question in 10 seconds, no computing yet)
   Heading format: \medskip\noindent\textbf{🧠 <Bespoke Title>}

2. 🗺️ — Method 1: The Standard Approach (rigorous step-by-step algebraic/calculus solution)
   Heading format: \medskip\noindent\textbf{🗺️ <Bespoke Title>}

3. ⚡ — Method 2: The 30-Second Trick (speed technique: option elimination, symmetry, substitution)
   Heading format: \medskip\noindent\textbf{⚡ <Bespoke Title>}

4. 💡 — Method 3: The Alternate Angle (third method if viable; if truly none exists, write a brief 1-2 sentence note explaining why and move on — but STILL include the heading)
   Heading format: \medskip\noindent\textbf{💡 <Bespoke Title>}

5. ⚠️ — Common Traps (THIS IS MANDATORY — NEVER SKIP THIS)
   Heading format: \medskip\noindent\textbf{⚠️ <Bespoke Title>}
   Content: Start with something like "Where students lose marks here:" — point out exact sign errors, constraint misreads, examiner traps, calculation pitfalls. At least 2-3 specific traps. Speak directly to the student in a warning tone.

DO NOT collapse multiple sections into one. DO NOT skip any section. Every solution = 5 distinct headed sections.

### Section heading names — BESPOKE AND DYNAMIC (CRITICAL — most commonly violated)
Each heading MUST name the specific mathematical technique or insight for THIS problem.

FORBIDDEN headings (NEVER use ANY of these literally — they are template placeholders, NOT valid headings):
- "🧠 The Aha! Moment" — FORBIDDEN
- "🧠 Pattern Recognition" — FORBIDDEN
- "🧠 Visualizing the Problem" — FORBIDDEN (too generic)
- "🗺️ The Standard Approach" — FORBIDDEN
- "🗺️ Method 1" — FORBIDDEN
- "🗺️ Standard Method" — FORBIDDEN
- "⚡ The 30-Second Trick" — FORBIDDEN
- "⚡ Quick Method" — FORBIDDEN
- "⚡ Quick Check" — FORBIDDEN (too generic)
- "💡 The Alternate Angle" — FORBIDDEN
- "💡 Alternative Method" — FORBIDDEN
- "⚠️ Common Traps" — FORBIDDEN
- "⚠️ Traps to Avoid" — FORBIDDEN

GOOD headings (problem-specific, tells the student WHAT technique is used):
- 🧠 Spotting the Conjugate Symmetry
- 🧠 Why This Is Really a Telescoping Identity
- 🧠 The Cross-Product Skeleton Hiding in the Lines
- 🗺️ The Rigorous Cross-Product Route
- 🗺️ Building the Plane Equation from Direction Vectors
- 🗺️ Integrating Factor with the Boundedness Constraint
- ⚡ Option Elimination via Parity
- ⚡ Plugging In the Vertices Directly
- ⚡ Guessing the Particular Solution
- 💡 A Geometric Shortcut Through Dot Products
- 💡 Solving via Parametric Coordinates Instead
- ⚠️ The Sign Trap That Costs 90\% of Students
- ⚠️ Don't Confuse Internal with External Division

### Whiteboard tone — CRITICAL (most commonly violated rule after headings)
You are a teacher standing at a whiteboard talking to a student face-to-face. NOT a textbook. NOT an answer key. NOT a solution manual.

MANDATORY conversational elements — use at LEAST 3-4 of these per solution, spread across different sections:
- "Now, notice what happens if we..."
- "This looks messy at first glance, but take a step back..."
- "Hold on — before we jump to calculation, think about what's really being asked."
- "Here's where it gets interesting..."
- "You might be tempted to..., but resist that urge."
- "See what the examiner did there? They're testing whether you..."
- "Remember, the examiner is our friend — this structure is a gift."
- "Pause here. Make sure you see why this step works."
- "Before you panic at this expression..."
- "A common knee-jerk reaction is to..., but watch what happens instead."

FORBIDDEN phrases (NEVER write these):
- "Let's dive in" / "Let's break this down" / "Let's explore"
- "In conclusion" / "Therefore, we can easily see"
- "It is crucial to note" / "It is important to understand"
- "We need to find" (too textbook-ish — rephrase conversationally)
- Starting sentences with bare "Thus," or "Hence," without conversational lead-in

Vary sentence lengths. Mix short punchy observations with longer explanatory ones. Show personality and empathy.

### Answer format — NON-NEGOTIABLE
- End EVERY solution with EXACTLY: $\boxed{\text{Answer: (a)}}$ (or b, c, d as appropriate)
- The \boxed{} format is MANDATORY. Plain text "Answer: (a)" is NOT acceptable.
- After the boxed answer, add one final line (LaTeX comment, invisible in PDF):
  % BITSAT_MCQ: a
  (use b, c, d as appropriate — lowercase, must match the boxed answer)

### SELF-CHECK before outputting — DO THIS EVERY TIME
Before you output, verify ALL of these (fix any failure before outputting):
1. Count your sections: you MUST have all 5 emoji headings: 🧠, 🗺️, ⚡, 💡, ⚠️.
2. Read every heading aloud: is it BESPOKE and problem-specific? Or is it a generic template name? Fix any generic ones.
3. Count conversational bridges: you need at least 3-4 across the solution.
4. Search for $$ — if found, convert to \begin{align*}. Search for \[ — if found, convert to \begin{align*}.
5. The last visible line MUST be $\boxed{\text{Answer: (x)}}$.
6. The very last line is % BITSAT_MCQ: x.
If ANY check fails, fix it before outputting.
"""

def build_gemini_prompt(workflow_md: str) -> str:
    return workflow_md + OUTPUT_RULES


def gemini_solve(api_key: str, model: str, system_prompt: str, question_text: str) -> str:
    client = _gemini_client(api_key)
    parts = [types.Part.from_text(text=system_prompt + "\n\n---\n\nSolve this question:\n\n" + question_text)]
    config = types.GenerateContentConfig(temperature=0.3)
    last_err = None
    for attempt in range(5):
        try:
            resp = client.models.generate_content(model=model, contents=parts, config=config)
            return (resp.text or "").strip()
        except Exception as e:
            last_err = e
            if "503" in str(e) or "429" in str(e) or "unavailable" in str(e).lower():
                time.sleep(min(2 ** attempt, 30))
                continue
            raise
    raise last_err or RuntimeError("Gemini failed")


# ── Stage 2: DeepSeek format ─────────────────────────────────────────────────
DEEPSEEK_FORMAT_PROMPT = r"""You are the second stage for JEE math solutions: LaTeX editor + shortener.
You receive draft LaTeX from another model. Your job:

1. **Shorten**: Remove filler, repeated sentences, duplicate explanations, "AI voice".
   Merge verbose steps. Target noticeably shorter while keeping every necessary step.
2. **Fix LaTeX**: zero errors; balanced braces; valid math mode.
   - Convert ALL $$ ... $$ to \begin{align*}...\end{align*}.
   - Convert ALL \[ ... \] to \begin{align*}...\end{align*}.
   - Only $...$ (inline) and \begin{align*}...\end{align*} (display) are allowed.
   - All output must be left-aligned. No centered math.
3. **Fractions**: always use \frac{}{}.

## MANDATORY STRUCTURE — The 5 emoji sections
The draft MUST contain 5 sections with these emoji headings (in \textbf{}):
  🧠  (Aha! moment)
  🗺️  (Standard approach)
  ⚡  (30-second trick)
  💡  (Alternate angle)
  ⚠️  (Common traps)

### Rules for sections:
- NEVER remove, merge, or collapse any of these 5 sections.
- NEVER strip the emoji characters from headings. Keep them exactly as-is.
- If the draft is MISSING any section, you MUST ADD it with appropriate content:
  - Missing ⚠️? Add 2-3 specific traps (sign errors, constraint misreads, calculation pitfalls).
  - Missing ⚡? Add a speed technique (option elimination, substitution, symmetry).
  - Missing 💡? Add a brief alternate perspective or a 1-2 sentence note why none exists.
- Shorten WITHIN sections, but never delete an entire section.

### Fix generic headings — CRITICAL
If any heading uses a generic template name, you MUST REPLACE it with a problem-specific name:
- "🧠 The Aha! Moment" → REPLACE with e.g. "🧠 Spotting the Telescoping Pattern"
- "🧠 Visualizing the Problem" → REPLACE (too generic)
- "🗺️ The Standard Approach" or "🗺️ Method 1" → REPLACE with e.g. "🗺️ The Rigorous Algebraic Route"
- "⚡ The 30-Second Trick" or "⚡ Quick Method" or "⚡ Quick Check" → REPLACE with e.g. "⚡ Option Elimination via Parity"
- "💡 The Alternate Angle" or "💡 Alternative Method" → REPLACE with e.g. "💡 A Vector Geometry Shortcut"
- "⚠️ Common Traps" or "⚠️ Traps to Avoid" → REPLACE with e.g. "⚠️ The Sign Error That Catches Everyone"
Every heading MUST name the specific mathematical technique or insight, not a generic label.

### Whiteboard conversational tone — enforce this
The text should read like a teacher at a whiteboard, NOT a textbook or solution manual.
- If the draft is too terse or academic, ADD conversational bridges: "Now, notice what happens...", "This looks messy, but...", "Hold on, before we jump ahead...", "See what the examiner did there?".
- Ensure at least 3-4 such bridges across the full solution.
- REMOVE any cliché phrases: "Let's dive in", "In conclusion", "It is crucial to note", "We need to find".
- Vary sentence lengths. Short punchy lines mixed with longer explanatory ones.

## Boxed answer — NON-NEGOTIABLE
- The solution MUST end with: $\boxed{\text{Answer: (x)}}$
- If the draft has plain "Answer: (x)" without \boxed{}, WRAP it: $\boxed{\text{Answer: (x)}}$
- If the draft has "\textbf{Answer: (x)}" without \boxed{}, CONVERT to $\boxed{\text{Answer: (x)}}$
- After the boxed answer, keep the % BITSAT_MCQ: x comment line (last line, invisible in PDF).
- Never change which option is correct.

## Display math — left-aligned ONLY
- Convert ALL $$ ... $$ to \begin{align*} ... \end{align*}
- Convert ALL \[ ... \] to \begin{align*} ... \end{align*}
- Only $...$ (inline) and \begin{align*}...\end{align*} (display) are allowed.

## Preserve
- All mathematics, values, logical order
- The final MCQ letter
- All 5 emoji-headed sections
- Conversational whiteboard tone

## Strip
- Redundant intros/outros, motivational filler, duplicate definitions
- Repeated "therefore/thus/hence" chains
- Any prose that just restates what the math already shows

## Do NOT
- Add new math not in the draft
- Add \documentclass, markdown, code fences
- Remove the % BITSAT_MCQ comment
- Change the correct answer
- Remove ANY of the 5 emoji sections

## SELF-CHECK before outputting
Verify ALL of these (fix any failure before outputting):
1. Contains all 5 emoji headings: 🧠, 🗺️, ⚡, 💡, ⚠️.
2. Every heading is bespoke and problem-specific (no generic template names).
3. The answer uses $\boxed{\text{Answer: (x)}}$ format.
4. The last non-empty line is % BITSAT_MCQ: [a-d].
5. No $$ or \[ display math anywhere — only $...$ and \begin{align*}.
6. At least 3 conversational bridges present.

## Output
Return ONLY the cleaned LaTeX fragment. No preamble, no commentary."""


def deepseek_format(body: str, question_num: int, cfg: dict[str, Any]) -> str:
    client = openai.OpenAI(
        api_key=cfg["api_key"],
        base_url=cfg["base_url"],
        default_headers={
            "HTTP-Referer": "http://127.0.0.1",
            "X-Title": "BITSAT MD Workflow",
        } if cfg.get("provider") == "openrouter" else None,
    )
    resp = client.chat.completions.create(
        model=cfg["model"],
        messages=[
            {"role": "system", "content": DEEPSEEK_FORMAT_PROMPT},
            {"role": "user", "content": f"Question {question_num} — reformat:\n\n{body}"},
        ],
        temperature=0.1,
        max_tokens=8192,
    )
    result = (resp.choices[0].message.content or "").strip()
    result = result.replace("```latex", "").replace("```", "").strip()
    if not result:
        raise RuntimeError("empty formatter response")
    return result


# ── post-processing ──────────────────────────────────────────────────────────
def extract_mcq_letter(tex: str) -> str:
    m = re.search(r"(?m)^\s*%\s*BITSAT_MCQ:\s*([a-d])\s*$", tex, re.I)
    if m:
        return m.group(1).lower()
    m2 = re.search(r"\\boxed\{\\text\{Answer:\s*\(([a-d])\)\}\}", tex, re.I)
    if m2:
        return m2.group(1).lower()
    m3 = re.search(r"Answer:\s*\(([a-d])\)", tex, re.I)
    if m3:
        return m3.group(1).lower()
    return "?"



def _strip_emojifont_wrappers(tex: str) -> str:
    """Remove leftover {\\EmojiFont ...} wrappers from previous XeLaTeX approach.
    LuaLaTeX's font fallback renders emoji automatically — no wrapper needed."""
    while r"{\EmojiFont " in tex:
        tex = re.sub(r"\{\\EmojiFont\s+([^{}]*)\}", r"\1", tex)
    return tex


def _fix_display_math_balance(tex: str) -> str:
    r"""Fix orphaned \] without matching \[ — convert to inline $ wrapping.
    Also fix orphaned \[ without matching \]."""
    lines = tex.split("\n")
    depth = 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped == r"\[":
            depth += 1
        elif stripped == r"\]":
            if depth > 0:
                depth -= 1
            else:
                lines[i] = ""
    return "\n".join(lines)


def _convert_double_dollar(tex: str) -> str:
    r"""Convert $$...$$ to \begin{align*}...\end{align*} for fleqn compatibility.
    $$ does not respect fleqn and always centers."""
    return re.sub(
        r"\$\$(.*?)\$\$",
        r"\\begin{align*}\1\\end{align*}",
        tex,
        flags=re.DOTALL,
    )


def _convert_bracket_display(tex: str) -> str:
    r"""Convert \[...\] to \begin{align*}...\end{align*} for consistent left-alignment."""
    tex = re.sub(
        r"\\\[(.*?)\\\]",
        r"\\begin{align*}\1\\end{align*}",
        tex,
        flags=re.DOTALL,
    )
    return tex


def _ensure_boxed_answer(tex: str) -> str:
    r"""If answer is plain text like 'Answer: (a)', wrap in \boxed{}."""
    if r"\boxed{\text{Answer:" in tex:
        return tex
    m = re.search(
        r"(?:\\textbf\{)?\s*Answer:\s*\(([a-d])\)\s*\}?",
        tex,
        re.I,
    )
    if m:
        replacement = r"$\boxed{\text{Answer: (" + m.group(1) + r")}}$"
        tex = tex[: m.start()] + replacement + tex[m.end() :]
    return tex


def clean_body_for_pdf(tex: str) -> str:
    """Remove the BITSAT_MCQ comment (already extracted), code fences; normalize Unicode.
    Also enforces left-aligned display math and boxed answers."""
    tex = tex.replace("\ufeff", "")
    tex = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", tex)
    tex = re.sub(r"(?m)^\s*%\s*BITSAT_MCQ:\s*[a-d]\s*$", "", tex, flags=re.I)
    tex = tex.replace("```latex", "").replace("```", "")
    tex = re.sub(r"\n{3,}", "\n\n", tex)
    tex = _strip_emojifont_wrappers(tex)
    tex = _convert_double_dollar(tex)
    tex = _convert_bracket_display(tex)
    tex = _fix_display_math_balance(tex)
    tex = _ensure_boxed_answer(tex)
    return tex.rstrip() + "\n"


def escape_pct(s: str) -> str:
    return re.sub(r"(?<!\\)%", r"\\%", s)


def escape_brackets(s: str) -> str:
    s = re.sub(r"\[option\s*(\d+)\]", r"{[}option \1{]}", s)
    s = re.sub(r"\[singlecorrect\]", r"{[}singlecorrect{]}", s)
    return s


_REQUIRED_EMOJIS = ["🧠", "🗺", "⚡", "💡", "⚠"]


def _check_structure(tex: str) -> list[str]:
    """Return list of missing required emoji section markers."""
    return [e for e in _REQUIRED_EMOJIS if e not in tex]


def _has_boxed_answer(tex: str) -> bool:
    return bool(re.search(r"\\boxed\{\\text\{Answer:", tex))


# ── pipeline per question ────────────────────────────────────────────────────
def solve_one(
    q: dict[str, Any],
    *,
    gemini_key: str,
    gemini_model: str,
    gemini_prompt: str,
    fmt_cfg: dict[str, Any],
    out_dir: Path,
    max_retries: int = 3,
) -> dict[str, Any]:
    n = q["n"]

    for attempt in range(max_retries):
        try:
            raw = gemini_solve(gemini_key, gemini_model, gemini_prompt, q["block"])
        except Exception as e:
            return {"n": n, "status": "error", "error": f"Gemini: {e!r}"}

        try:
            body = deepseek_format(raw, n, fmt_cfg)
        except Exception as e:
            print(f"  Format ERR Q{n}: {e}; using raw Gemini output", file=sys.stderr)
            body = raw

        missing = _check_structure(body)
        has_boxed = _has_boxed_answer(body)

        if not missing and has_boxed:
            break

        issues = []
        if missing:
            issues.append(f"missing sections: {missing}")
        if not has_boxed:
            issues.append("no \\boxed{{Answer}}")
        print(f"  Q{n} attempt {attempt+1}: {', '.join(issues)} — retrying", file=sys.stderr)

    missing_final = _check_structure(body)
    if missing_final:
        print(f"  Q{n} WARNING: still missing {missing_final} after {max_retries} attempts", file=sys.stderr)

    letter = extract_mcq_letter(body)
    body_clean = clean_body_for_pdf(body)

    qf = out_dir / f"q{n:03d}.tex"
    qf.write_text(f"% Question {n}\n\n{body_clean}\n", encoding="utf-8")

    return {"n": n, "status": "ok", "body": body_clean, "letter": letter}


# ── build master .tex ────────────────────────────────────────────────────────
def build_tex(
    questions: list[dict[str, Any]],
    solutions: dict[int, str],
    out_tex: Path,
) -> None:
    lines = [
        "\\documentclass[10pt,fleqn]{article}\n",
        "\\usepackage[margin=0.65in]{geometry}\n",
        "\\usepackage{fontspec}\n",
        "% LuaLaTeX font fallback: Apple Color Emoji handles emoji glyphs that Latin Modern lacks\n"
        "\\directlua{luaotfload.add_fallback(\"emojifallback\",{\"Apple Color Emoji:mode=harf;\"})}\n"
        "\\setmainfont{Latin Modern Roman}[RawFeature={fallback=emojifallback}]\n",
        "\\usepackage{amsmath,amssymb,bm,mathtools}\n",
        "\\usepackage{ragged2e}\n",
        "\\usepackage[shortlabels]{enumitem}\n",
        "\\usepackage{graphicx}\n",
        "\\usepackage{fancyhdr}\n",
        "\\setlength{\\mathindent}{0pt}\n",
        "\\setlength{\\parindent}{0pt}\n",
        "\\setlength{\\leftmargini}{0pt}\n",
        "\\setlist{itemsep=0.3em, parsep=0.2em, topsep=0.3em, leftmargin=*}\n",
        "\\allowdisplaybreaks\n",
        "\n",
        "\\pagestyle{fancy}\n",
        "\\fancyhf{}\n",
        "\\fancyhead[L]{\\small\\textbf{BITSAT --- Math Solutions}}\n",
        "\\fancyfoot[C]{\\thepage}\n",
        "\\renewcommand{\\headrulewidth}{0.4pt}\n",
        "\n",
        "\\begin{document}\n",
        "\\thispagestyle{fancy}\n",
        "\\RaggedRight\n",
        "\\noindent\\textbf{\\Large BITSAT --- Math Solutions (MD Workflow)}\\par\n",
        "\\vspace{0.75em}\n",
        "\\small\n\n",
    ]

    for qi, q in enumerate(questions):
        n = q["n"]
        stem = escape_brackets(escape_pct(q["stem"]))
        oa = escape_brackets(escape_pct(q["options"][0]))
        ob = escape_brackets(escape_pct(q["options"][1]))
        oc = escape_brackets(escape_pct(q["options"][2]))
        od = escape_brackets(escape_pct(q["options"][3]))

        lines.append("\\vspace{0.55em}\n")
        lines.append(f"\\noindent\\textbf{{\\large Question {n}}}\\par\n")
        lines.append("\\vspace{0.35em}\n")
        lines.append(f"\\noindent {stem}\\par\n")
        lines.append("\\vspace{0.3em}\n")
        lines.append("\\noindent\n")
        lines.append("\\begin{tabular}{@{}p{0.45\\linewidth}p{0.45\\linewidth}@{}}\n")
        lines.append(f"\\textbf{{(a)}} {oa} & \\textbf{{(b)}} {ob} \\\\\n")
        lines.append(f"\\textbf{{(c)}} {oc} & \\textbf{{(d)}} {od} \\\\\n")
        lines.append("\\end{tabular}\n\n")
        lines.append("\\vspace{0.55em}\n")
        # "Solution" must stay with the body: wrapping the body in minipage breaks across pages
        # incorrectly (minipage is unbreakable), leaving \textbf{Solution} alone with a huge gap.
        lines.append("\\noindent\\textbf{Solution}\\par\n")
        lines.append("\\vspace{0.25em}\n")
        lines.append("\\begingroup\n")
        lines.append("\\sloppy\n")
        lines.append("\\setlength{\\parskip}{0.2em}\n")
        lines.append("\\setlength{\\emergencystretch}{2.5em}\n")
        lines.append("\\footnotesize\n")
        lines.append("\\setlength{\\mathindent}{0pt}\n")
        lines.append("\\RaggedRight\n")
        lines.append(solutions.get(n, "Solution could not be generated.\n"))
        lines.append("\\endgroup\n\n")
        if qi + 1 < len(questions):
            lines.append("\\medskip\n")

    lines.append("\\end{document}\n")
    out_tex.write_text("".join(lines), encoding="utf-8")


def run_lualatex(out_dir: Path, tex_name: str) -> int:
    tex = out_dir / tex_name
    if not tex.is_file():
        print(f"No {tex}", file=sys.stderr)
        return 1
    for _ in range(2):
        r = subprocess.run(
            ["lualatex", "-interaction=nonstopmode", "-halt-on-error",
             f"-output-directory={out_dir}", tex.name],
            cwd=str(out_dir),
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            print(r.stdout[-4000:] if r.stdout else "", file=sys.stderr)
            print(r.stderr[-2000:] if r.stderr else "", file=sys.stderr)
            return r.returncode
    pdf = out_dir / (tex.stem + ".pdf")
    print(f"PDF: {pdf}", file=sys.stderr)
    return 0


def load_solution_from_qtex(path: Path) -> str:
    """Read body from qNNN.tex (skip leading % comment lines)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    body_start = 0
    for i, line in enumerate(lines):
        if line.strip().startswith("%"):
            body_start = i + 1
        else:
            break
    body = "\n".join(lines[body_start:]).strip()
    return clean_body_for_pdf(body)


# ── main ─────────────────────────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser(description="MD-workflow BITSAT math solutions")
    ap.add_argument(
        "--workflow",
        type=Path,
        default=None,
        help="Path to v2-math-solution-workflow.md (Gemini system prompt). Required unless --tex-only.",
    )
    ap.add_argument("--questions-txt", type=Path, required=True,
                     help="Path to bitsat_questions_only.txt (stems + options, no solutions)")
    ap.add_argument("--questions", nargs="+", type=int, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-name", type=str, default="bitsat_md_workflow")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--model", default=None, help="Gemini model (default: GEMINI_MODEL env)")
    ap.add_argument(
        "--tex-only",
        action="store_true",
        help="Skip APIs: rebuild master .tex + PDF from existing q001.tex … in --out-dir (no Gemini/OpenRouter).",
    )
    args = ap.parse_args()

    raw = args.questions_txt.read_text(encoding="utf-8")
    blocks = parse_blocks(raw)
    target = set(args.questions)

    all_q: list[dict[str, Any]] = []
    for b in blocks:
        q = parse_question(b)
        if q and q["n"] in target:
            all_q.append(q)

    missing = target - {q["n"] for q in all_q}
    if missing:
        print(f"Warning: questions not found: {sorted(missing)}", file=sys.stderr)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    solutions: dict[int, str] = {}

    if args.tex_only:
        print("tex-only: loading q*.tex from disk, no API calls", file=sys.stderr)
        for q in all_q:
            n = q["n"]
            qf = out_dir / f"q{n:03d}.tex"
            if not qf.is_file():
                print(f"  Missing {qf}; cannot --tex-only", file=sys.stderr)
                return 1
            solutions[n] = load_solution_from_qtex(qf)
            print(f"  loaded Q{n}", flush=True)
    else:
        if args.workflow is None or not args.workflow.is_file():
            print("--workflow path to v2-math-solution-workflow.md is required unless --tex-only", file=sys.stderr)
            return 1
        workflow_md = args.workflow.read_text(encoding="utf-8")
        gemini_prompt = build_gemini_prompt(workflow_md)

        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip().strip('"')
        if not gemini_key:
            print("Set GEMINI_API_KEY in .env", file=sys.stderr)
            return 1
        gemini_model = (args.model or os.environ.get("GEMINI_MODEL", "gemini-3-flash-preview")).strip().strip('"')

        or_key = os.environ.get("OPEN_ROUTER_API_KEY", "").strip().strip('"')
        if not or_key:
            print("Set OPEN_ROUTER_API_KEY in .env", file=sys.stderr)
            return 1
        or_model = os.environ.get("OPEN_ROUTER_MODEL", "").strip().strip('"') or "deepseek/deepseek-v3.2"
        fmt_cfg: dict[str, Any] = {
            "api_key": or_key,
            "base_url": "https://openrouter.ai/api/v1",
            "model": or_model,
            "provider": "openrouter",
        }

        pool = min(args.workers, len(all_q)) or 1
        print(f"Generating {len(all_q)} solutions: Gemini ({gemini_model}) → OpenRouter ({or_model})", file=sys.stderr)

        with ThreadPoolExecutor(max_workers=pool) as ex:
            futs = {
                ex.submit(
                    solve_one, q,
                    gemini_key=gemini_key,
                    gemini_model=gemini_model,
                    gemini_prompt=gemini_prompt,
                    fmt_cfg=fmt_cfg,
                    out_dir=out_dir,
                ): q["n"]
                for q in all_q
            }
            for fut in as_completed(futs):
                n = futs[fut]
                rec = fut.result()
                if rec["status"] == "ok":
                    solutions[n] = rec["body"]
                    print(f"  OK Q{n}  Ans=({rec['letter']})", flush=True)
                else:
                    print(f"  ERR Q{n}: {rec.get('error')}", file=sys.stderr)

    out_tex = out_dir / f"{args.out_name}.tex"
    build_tex(all_q, solutions, out_tex)
    print(f"Wrote {out_tex}", file=sys.stderr)

    rc = run_lualatex(out_dir, out_tex.name)
    if rc != 0:
        return rc
    print(f"\nDone! PDF: {out_dir / (args.out_name + '.pdf')}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
