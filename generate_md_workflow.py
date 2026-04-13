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

## Additional output rules (for PDF pipeline — follow strictly)
- Output a pure LaTeX fragment only. No \documentclass, no preamble, no \begin{document}.
- NO markdown syntax (no ** or *). Use \textbf{} for bold, \textit{} for italic.
- Refer to options as (a), (b), (c), (d) — never [option 1].
- Use $...$ for inline math. Use \begin{align*}...\end{align*} for multi-line displays (left-aligned).
- NEVER use $$ ... $$ — it centers output. All text must be left-aligned.
- Use \frac{}{} for fractions always.
- Do NOT use \includegraphics.
- For section headings use: \medskip\noindent\textbf{<emoji> <Bespoke Title>}
  The five emoji icons to use in order: the brain, the map, the lightning bolt, the lightbulb, the warning sign.
  LaTeX-safe emoji handling: wrap each emoji with the text command if needed, or simply include the UTF-8 character — the PDF engine (XeLaTeX) will handle it.
- End with exactly: $\boxed{\text{Answer: (a)}}$ through $\boxed{\text{Answer: (d)}}$
- After the boxed answer, add one final line (LaTeX comment, invisible in PDF):
  % BITSAT_MCQ: a
  (use b, c, d as appropriate — lowercase, must match the boxed answer)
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
   NEVER use $$ — use $...$ or \begin{align*}...\end{align*} only. All output left-aligned.
3. **Preserve emoji headings**: The draft uses emoji icons in \textbf{} section headings.
   Keep them exactly as-is (the PDF engine supports UTF-8 emoji).
4. **Fractions**: always use \frac{}{}.
5. **Boxed answer**: Keep the $\boxed{\text{Answer: (x)}}$ line at the end.
   After it, keep the % BITSAT_MCQ: x comment line (last line, invisible in PDF).
   Never change which option is correct.

## Preserve
- All mathematics, values, logical order
- The final MCQ letter
- Emoji headings

## Strip
- Redundant intros/outros, motivational filler, duplicate definitions
- Repeated "therefore/thus/hence" chains
- Any prose that just restates what the math already shows

## Do NOT
- Add new math not in the draft
- Add \documentclass, markdown, code fences
- Remove the % BITSAT_MCQ comment
- Change the correct answer

## Output
Return ONLY the cleaned LaTeX fragment. No preamble, no commentary.
The last non-empty line must be % BITSAT_MCQ: [a-d]."""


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
        max_tokens=4096,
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


def clean_body_for_pdf(tex: str) -> str:
    """Remove the BITSAT_MCQ comment (already extracted), code fences; normalize Unicode."""
    tex = tex.replace("\ufeff", "")
    tex = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", tex)
    tex = re.sub(r"(?m)^\s*%\s*BITSAT_MCQ:\s*[a-d]\s*$", "", tex, flags=re.I)
    tex = tex.replace("```latex", "").replace("```", "")
    tex = re.sub(r"\n{3,}", "\n\n", tex)
    tex = _strip_emojifont_wrappers(tex)
    return tex.rstrip() + "\n"


def escape_pct(s: str) -> str:
    return re.sub(r"(?<!\\)%", r"\\%", s)


def escape_brackets(s: str) -> str:
    s = re.sub(r"\[option\s*(\d+)\]", r"{[}option \1{]}", s)
    s = re.sub(r"\[singlecorrect\]", r"{[}singlecorrect{]}", s)
    return s


# ── pipeline per question ────────────────────────────────────────────────────
def solve_one(
    q: dict[str, Any],
    *,
    gemini_key: str,
    gemini_model: str,
    gemini_prompt: str,
    fmt_cfg: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    n = q["n"]
    try:
        raw = gemini_solve(gemini_key, gemini_model, gemini_prompt, q["block"])
    except Exception as e:
        return {"n": n, "status": "error", "error": f"Gemini: {e!r}"}

    try:
        body = deepseek_format(raw, n, fmt_cfg)
    except Exception as e:
        print(f"  Format ERR Q{n}: {e}; using raw Gemini output", file=sys.stderr)
        body = raw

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
        lines.append("\\noindent\\textbf{Solution}\\par\n")
        lines.append("\\vspace{0.25em}\n")
        lines.append("\\begingroup\n")
        lines.append("\\sloppy\n")
        lines.append("\\setlength{\\parskip}{0.2em}\n")
        lines.append("\\setlength{\\emergencystretch}{2.5em}\n")
        lines.append("\\footnotesize\n")
        lines.append("\\noindent\\begin{minipage}{\\linewidth}\n")
        lines.append("\\RaggedRight\n")
        lines.append(solutions.get(n, "Solution could not be generated.\n"))
        lines.append("\\end{minipage}\n")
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
