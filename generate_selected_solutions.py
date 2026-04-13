#!/usr/bin/env python3
"""
Generate Gemini solutions for selected BITSAT questions, optional formatter LLM pass, PDF.

Solve is always Google Gemini (multimodal: question text + images). Format pass is optional
DeepSeek via OpenRouter or direct DeepSeek — see bitsat_formatter_llm.load_formatter_config.

Model: GEMINI_MODEL in .env, or --model, or default gemini-2.5-flash.

Usage:
  python generate_selected_solutions.py --questions 39 47 86 91 134 135

Retry only failed questions (reuse good q*.tex, no extra API calls):
  python generate_selected_solutions.py --questions 39 47 86 91 134 135 --reuse-existing --regenerate 86 \\
    --out-dir bitsat/solution_gemini/my_run

Compare two models without overwriting q*.tex — use a separate --out-dir per model.

Fast run (Flash + no second LLM):
  python generate_selected_solutions.py --questions 39 47 86 91 134 135 --model gemini-2.5-flash \\
    --skip-format --workers 8 --out-dir bitsat/solution_gemini/compare_fast

V2 math workflow (Gemini 3 Flash solve → DeepSeek via OpenRouter format):
  python generate_selected_solutions.py --questions 39 --v2-math-workflow --model gemini-3-flash-preview

Each worker runs solve then format in sequence; use --workers N (default 8) so all questions
run in parallel when N >= number of questions.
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

def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(Path(__file__).resolve().parent / ".env", override=False)

_load_dotenv()

from google import genai
from google.genai import types

from bitsat_gemini_train import (
    build_multimodal_parts,
    generate_with_retry,
    ordered_image_paths,
    parse_blocks,
    project_root,
    resolve_bitsat_image,
)
from bitsat_formatter_llm import format_latex_fragment, load_formatter_config
from bitsat_prompts import (
    detect_subject,
    get_format_prompt,
    get_solve_prompt,
)


IMG_TAG = re.compile(r"<img\s+src=[\"']([^\"']+)[\"']", re.I)
_tls = threading.local()


def _thread_client(api_key: str) -> genai.Client:
    c = getattr(_tls, "client", None)
    if c is None:
        c = genai.Client(api_key=api_key)
        _tls.client = c
    return c


def parse_question_only(block: str, bitsat_dir: Path) -> dict[str, Any] | None:
    if "[solution]" in block:
        q_part = block.split("[solution]", 1)[0].strip()
    else:
        q_part = block.strip()
    qm = re.search(r"Question\s*\[(\d+)\]", q_part)
    if not qm:
        return None
    qnum = int(qm.group(1))
    qtext, qpaths = ordered_image_paths(q_part, bitsat_dir)
    return {
        "question_num": qnum,
        "question_raw": q_part,
        "question_with_placeholders": qtext,
        "question_image_paths": qpaths,
    }


def parse_question_block_full(block: str, bitsat_dir: Path) -> dict[str, Any] | None:
    if "[solution]" not in block:
        return None
    q_part = block.split("[solution]", 1)[0].strip()
    qm = re.search(r"Question\s*\[(\d+)\]", q_part)
    if not qm:
        return None
    n = int(qm.group(1))
    matches = list(re.finditer(r"\[option\s*([1-4])\]", q_part, re.I))
    stem_raw = q_part[: matches[0].start()].strip() if matches else q_part
    stem_raw = re.sub(
        r"^Question\s*\[\d+\]\s*\[singlecorrect\]\s*\n?", "", stem_raw, flags=re.M
    ).strip()
    opts: list[str] = []
    if matches:
        for i in range(len(matches)):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(q_part)
            opts.append(q_part[matches[i].end() : end].strip())
    while len(opts) < 4:
        opts.append("")
    opts = opts[:4]
    ak_match = re.search(r"answerkey\s*-\s*\(([a-d])\)", block, re.I)
    answer_key = ak_match.group(1).lower() if ak_match else None
    return {"n": n, "stem_raw": stem_raw, "options": opts, "answer_key": answer_key, "block": block}


def parse_question_stem_options(block: str, bitsat_dir: Path) -> dict[str, Any] | None:
    """Stem + options from a block with or without ``[solution]``. Does not read any bank answer key."""
    if "[solution]" in block:
        q_part = block.split("[solution]", 1)[0].strip()
    else:
        q_part = block.strip()
    qm = re.search(r"Question\s*\[(\d+)\]", q_part)
    if not qm:
        return None
    n = int(qm.group(1))
    matches = list(re.finditer(r"\[option\s*([1-4])\]", q_part, re.I))
    stem_raw = q_part[: matches[0].start()].strip() if matches else q_part
    stem_raw = re.sub(
        r"^Question\s*\[\d+\]\s*\[singlecorrect\]\s*\n?", "", stem_raw, flags=re.M
    ).strip()
    opts: list[str] = []
    if matches:
        for i in range(len(matches)):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(q_part)
            opts.append(q_part[matches[i].end() : end].strip())
    while len(opts) < 4:
        opts.append("")
    opts = opts[:4]
    return {"n": n, "stem_raw": stem_raw, "options": opts, "answer_key": None, "block": block}


def escape_pct(s: str) -> str:
    return re.sub(r"(?<!\\)%", r"\%", s)


def escape_brackets(s: str) -> str:
    s = re.sub(r"\[option\s*(\d+)\]", r"{[}option \1{]}", s)
    s = re.sub(r"\[singlecorrect\]", r"{[}singlecorrect{]}", s)
    return s


# Stem figures (chem structures, etc.) look huge at 0.5\linewidth; keep modest for print.
STEM_FIGURE_WIDTH = "0.18\\linewidth"
OPTION_FIGURE_WIDTH = "0.22\\linewidth"


def latex_for_text_with_images(text: str, bitsat_dir: Path, width: str = "0.6\\linewidth") -> str:
    parts = []
    pos = 0
    for m in IMG_TAG.finditer(text):
        if m.start() > pos:
            parts.append(escape_brackets(escape_pct(text[pos:m.start()])))
        img_path = resolve_bitsat_image(m.group(1), bitsat_dir)
        if img_path:
            # Filename only: \\graphicspath in the master doc points at bitsat/images/
            parts.append(
                f"\n\\begin{{center}}\n\\includegraphics[width={width}]{{{img_path.name}}}\n\\end{{center}}\n"
            )
        else:
            parts.append("[missing figure]")
        pos = m.end()
    if pos < len(text):
        parts.append(escape_brackets(escape_pct(text[pos:])))
    return "".join(parts)


def format_option(opt: str, bitsat_dir: Path) -> str:
    opt = opt.strip()
    if not opt:
        return r"\textemdash"
    if "<img" in opt.lower():
        return latex_for_text_with_images(opt, bitsat_dir, width=OPTION_FIGURE_WIDTH)
    return escape_brackets(escape_pct(opt))


def generate_solution(
    api_key: str,
    model: str,
    bitsat_dir: Path,
    parsed: dict[str, Any],
    *,
    v2_math: bool = False,
) -> dict[str, Any]:
    n = parsed["question_num"]
    client = _thread_client(api_key)
    try:
        subject = detect_subject(parsed["question_raw"])
        prompt = get_solve_prompt(subject, v2_math=v2_math)
        parts = build_multimodal_parts(prompt + "\n\n", parsed["question_raw"], bitsat_dir)
        config = types.GenerateContentConfig(temperature=0.2)
        resp = generate_with_retry(client, model, parts, config)
        body = (resp.text or "").strip()
        return {"question_num": n, "status": "ok", "body": body, "subject": subject}
    except Exception as e:
        return {"question_num": n, "status": "error", "error": repr(e)}


def format_solution_with_formatter(
    tex_body: str,
    question_num: int,
    cfg: dict[str, Any],
    *,
    subject: str = "math",
    v2_math: bool = False,
) -> str:
    """Polish LaTeX via OpenRouter (DeepSeek) or direct DeepSeek; raises after retries."""
    last_err: Exception | None = None
    system_prompt = get_format_prompt(subject, v2_math=v2_math)
    for attempt in range(4):
        try:
            return format_latex_fragment(
                tex_body,
                question_num,
                system_prompt=system_prompt,
                cfg=cfg,
            )
        except Exception as e:
            last_err = e
            if attempt < 3:
                time.sleep(min(8.0, 1.5 * (2**attempt)))
    raise last_err or RuntimeError("formatter LLM failed")


def solve_and_format_one(
    parsed: dict[str, Any],
    *,
    bitsat_dir: Path,
    out_dir: Path,
    api_key: str,
    model: str,
    fmt_cfg: dict[str, Any] | None,
    v2_math: bool = False,
) -> dict[str, Any]:
    """One thread: Gemini solve → optional format LLM → validate LaTeX (parallel across questions)."""
    n = parsed["question_num"]
    rec = generate_solution(api_key, model, bitsat_dir, parsed, v2_math=v2_math)
    if rec["status"] != "ok":
        return rec
    subject = rec.get("subject", "?")
    body = rec["body"]
    formatted = False
    use_v2_format = bool(v2_math and subject == "math")
    if fmt_cfg:
        try:
            body = format_solution_with_formatter(
                body,
                n,
                fmt_cfg,
                subject=subject if subject in ("physics", "chemistry", "math") else "math",
                v2_math=use_v2_format,
            )
            formatted = True
        except Exception as e:
            print(f"  Format ERR Q{n}: {e}; using raw solve text", file=sys.stderr)

    body = normalize_solution_body(body, bitsat_dir, v2_math=use_v2_format)

    ok, err_snippet = validate_latex_fragment(body, out_dir, bitsat_dir)
    if not ok:
        print(f"  LaTeX validation FAILED Q{n}: {err_snippet[:200]}", file=sys.stderr)
        print(f"  Retrying Q{n} solve+format...", file=sys.stderr)
        rec2 = generate_solution(api_key, model, bitsat_dir, parsed, v2_math=v2_math)
        if rec2["status"] == "ok":
            body2 = rec2["body"]
            if fmt_cfg:
                try:
                    body2 = format_solution_with_formatter(
                        body2,
                        n,
                        fmt_cfg,
                        subject=subject if subject in ("physics", "chemistry", "math") else "math",
                        v2_math=use_v2_format,
                    )
                    formatted = True
                except Exception:
                    pass
            body2 = normalize_solution_body(body2, bitsat_dir, v2_math=use_v2_format)
            ok2, _ = validate_latex_fragment(body2, out_dir, bitsat_dir)
            if ok2:
                body = body2
                print(f"  LaTeX validation OK Q{n} (retry succeeded)", file=sys.stderr)
            else:
                print(f"  LaTeX validation still FAILED Q{n} on retry; using best attempt", file=sys.stderr)

    mcq_letter: str | None = resolve_mcq_letter(body) if use_v2_format else None
    if use_v2_format:
        body = strip_v2_boxed_answer_footer(body)

    return {
        "question_num": n,
        "status": "ok",
        "body": body,
        "formatted": formatted,
        "subject": subject,
        "mcq_letter": mcq_letter,
    }


def md_to_latex(tex: str, *, preserve_boxed: bool = False) -> str:
    """Convert leftover markdown formatting to proper LaTeX."""
    blocks: list[str] = []

    def _shield_align(m: re.Match[str]) -> str:
        blocks.append(m.group(0))
        return f"__MDLATEX_BLOCK_{len(blocks) - 1}__"

    # *-italic regex must not see * in \\begin{align*} ... \\end{align*} (matches begin to end).
    tex = re.sub(
        r"\\begin\{align\*?\}.*?\\end\{align\*?\}",
        _shield_align,
        tex,
        flags=re.DOTALL,
    )
    tex = re.sub(
        r"\\begin\{aligned\*?\}.*?\\end\{aligned\*?\}",
        _shield_align,
        tex,
        flags=re.DOTALL,
    )
    tex = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", tex)
    tex = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"\\textit{\1}", tex)
    for i, b in enumerate(blocks):
        tex = tex.replace(f"__MDLATEX_BLOCK_{i}__", b)
    option_map = {"1": "a", "2": "b", "3": "c", "4": "d"}
    tex = re.sub(
        r"\[option\s*([1-4])\]",
        lambda m: f"({option_map[m.group(1)]})",
        tex,
    )
    tex = re.sub(r"option\s*\(([1-4])\)", lambda m: f"({option_map[m.group(1)]})", tex)
    if not preserve_boxed:
        tex = re.sub(r"\$\\boxed\{(.+?)\}\$", r"\\fbox{\1}", tex)
        tex = re.sub(r"\\boxed\{(.+?)\}", r"\\fbox{\1}", tex)
    tex = tex.replace("```latex", "").replace("```", "")
    return tex


UNICODE_SUBS: dict[str, str] = {
    "₀": r"$_0$", "₁": r"$_1$", "₂": r"$_2$", "₃": r"$_3$", "₄": r"$_4$",
    "₅": r"$_5$", "₆": r"$_6$", "₇": r"$_7$", "₈": r"$_8$", "₉": r"$_9$",
    "⁰": r"$^0$", "¹": r"$^1$", "²": r"$^2$", "³": r"$^3$", "⁴": r"$^4$",
    "⁵": r"$^5$", "⁶": r"$^6$", "⁷": r"$^7$", "⁸": r"$^8$", "⁹": r"$^9$",
    "→": r"$\to$", "←": r"$\leftarrow$", "↔": r"$\leftrightarrow$",
    "≥": r"$\geq$", "≤": r"$\leq$", "≠": r"$\neq$",
    "×": r"$\times$", "÷": r"$\div$", "±": r"$\pm$", "∓": r"$\mp$",
    "°": r"$^\circ$", "Å": r"\AA{}", "α": r"$\alpha$", "β": r"$\beta$",
    "γ": r"$\gamma$", "δ": r"$\delta$", "Δ": r"$\Delta$", "λ": r"$\lambda$",
    "π": r"$\pi$", "θ": r"$\theta$", "μ": r"$\mu$", "ω": r"$\omega$",
    "Ω": r"$\Omega$", "σ": r"$\sigma$", "ρ": r"$\rho$", "ε": r"$\varepsilon$",
    "φ": r"$\varphi$", "Φ": r"$\Phi$", "ψ": r"$\psi$", "η": r"$\eta$",
    "ν": r"$\nu$", "τ": r"$\tau$", "ξ": r"$\xi$",
    "∞": r"$\infty$", "∑": r"$\sum$", "∏": r"$\prod$", "∫": r"$\int$",
    "√": r"$\sqrt{}$", "∂": r"$\partial$", "∇": r"$\nabla$",
    "·": r"$\cdot$", "•": r"$\bullet$",
    "≈": r"$\approx$", "∝": r"$\propto$", "∈": r"$\in$", "∀": r"$\forall$",
    "∃": r"$\exists$", "∅": r"$\emptyset$",
}


def sanitize_formatter_latex(tex: str) -> str:
    """Fix common broken output from formatter LLMs (invalid align env, meta lines, Unicode)."""
    preamble_patterns = [
        r"^\s*Here'?s?\s+the\s+reformatted\s+LaTeX[^:]*:\s*\n*",
        r"^\s*Here\s+is\s+the\s+reformatted[^:]*:\s*\n*",
        r"^\s*Reformatted\s+LaTeX[^:]*:\s*\n*",
        r"^\s*Output:\s*\n*",
        r"^\s*Solution:\s*\n*",
    ]
    for pat in preamble_patterns:
        tex = re.sub(pat, "", tex, flags=re.MULTILINE | re.IGNORECASE)
    tex = tex.replace("\\begin{align\\textit{}", "\\begin{align*}")
    tex = tex.replace("\\begin{align\\textit{}}", "\\begin{align*}")
    tex = re.sub(r"\\end\{align\}\}", r"\\end{align*}", tex)
    tex = re.sub(r"\\fbox\{\\text\{([^}]*)\}\}", r"\1", tex)
    tex = re.sub(r"The final answer is[^\n]*\n?", "", tex, flags=re.IGNORECASE)
    for ch, repl in UNICODE_SUBS.items():
        tex = tex.replace(ch, repl)
    tex = fix_text_subscripts(tex)
    return tex


def fix_text_subscripts(tex: str) -> str:
    r"""Convert \text{X}_Y patterns to proper inline math $\mathrm{X}_Y$."""
    tex = re.sub(
        r"\\text\{([A-Za-z0-9]+)\}_\\text\{([A-Za-z0-9]+)\}",
        r"$\\mathrm{\1}_{\\mathrm{\2}}$",
        tex,
    )
    tex = re.sub(
        r"\\text\{([A-Za-z0-9]+)\}_\{([A-Za-z0-9]+)\}",
        r"$\\mathrm{\1_{\2}}$",
        tex,
    )
    tex = re.sub(
        r"\\text\{([A-Za-z0-9]+)\}_([0-9]+)",
        r"$\\mathrm{\1_{\2}}$",
        tex,
    )
    tex = re.sub(r"\$\$+", "$", tex)
    return tex


def load_cached_solution_body(qfile: Path) -> str | None:
    """Read body from qNNN.tex (skip leading % comment lines). Returns None if missing or unusable."""
    if not qfile.is_file():
        return None
    try:
        text = qfile.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    lines = text.splitlines()
    body_start = 0
    for i, line in enumerate(lines):
        if line.strip().startswith("%"):
            body_start = i + 1
        else:
            break
    body = "\n".join(lines[body_start:]).strip()
    if len(body) < 8:
        return None
    return body


def _strip_pdf_problematic_emoji(s: str) -> str:
    """pdflatex with inputenc often fails on emoji; strip common pictograph ranges."""
    return re.sub(r"[\U00002600-\U000027BF\U0001F300-\U0001FAFF]", "", s)


def normalize_solution_body(body: str, bitsat_dir: Path, *, v2_math: bool = False) -> str:
    """Same post-processing as after a fresh API solve."""
    body = md_to_latex(body, preserve_boxed=v2_math)
    body = sanitize_formatter_latex(body)
    if v2_math:
        body = _strip_pdf_problematic_emoji(body)
    body = strip_includegraphics_missing_files(body, bitsat_dir)
    return body


def strip_includegraphics_missing_files(tex: str, bitsat_dir: Path) -> str:
    """Remove \\includegraphics{...} when the file is not under bitsat/images (models often hallucinate names)."""
    img_dir = bitsat_dir / "images"

    def _resolve_exists(fname: str) -> bool:
        fname = fname.strip()
        if not fname:
            return False
        base = Path(fname).name
        paths = [img_dir / base]
        if Path(base).suffix.lower() not in {".png", ".jpg", ".jpeg", ".pdf", ".gif"}:
            for ext in (".png", ".jpg", ".jpeg", ".pdf"):
                paths.append(img_dir / (base + ext))
        return any(p.is_file() for p in paths)

    def _repl(m: re.Match[str]) -> str:
        return m.group(0) if _resolve_exists(m.group(1)) else ""

    tex = re.sub(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", _repl, tex)
    tex = re.sub(r"\n{3,}", "\n\n", tex)
    return tex


def strip_answer_paragraph(tex: str) -> str:
    tex = re.sub(
        r"^\s*\\paragraph\{Answer:\}\s*\\textbf\{[^}]*\}\s*$", "", tex, flags=re.MULTILINE
    )
    tex = re.sub(r"The final answer is.*$", "", tex, flags=re.MULTILINE)
    tex = re.sub(r"The correct option is.*$", "", tex, flags=re.MULTILINE)
    tex = re.sub(r"\n{3,}", "\n\n", tex)
    return tex.rstrip() + "\n"


def strip_v2_boxed_answer_footer(tex: str) -> str:
    """Remove trailing \\boxed{Answer: (x)} and similar duplicate answer lines (v2 math PDF shows Ans. in header)."""
    s = tex.rstrip()
    peel = [
        re.compile(r"\s*\$\\boxed\{\\text\{Answer:\s*\([a-d]\)\}\}\s*\$", re.I),
        re.compile(r"\s*\\boxed\{\\text\{Answer:\s*\([a-d]\)\}\}", re.I),
        re.compile(r"\s*\$\\boxed\{\\text\{Answer:\s*[^}]+\}\}\s*\$"),
        re.compile(r"\s*\\boxed\{\\text\{Answer:\s*[^}]+\}\}"),
        re.compile(r"\s*\\medskip\s*\$\\boxed\{[^\n]+\}\s*\$", re.I),
        re.compile(r"\s*\\medskip\s*\\boxed\{[^\n]+\}", re.I),
        re.compile(r"\s*\\noindent\s*\$?\\boxed\{[^\n]+\}\$?", re.I),
    ]
    for _ in range(10):
        orig = s
        for p in peel:
            s = p.sub("", s).rstrip()
        s = re.sub(
            r"\s*\\textbf\{Answer:\s*\([a-d]\)\}\s*$",
            "",
            s,
            flags=re.I | re.MULTILINE,
        )
        s = re.sub(r"\s*Answer:\s*\([a-d]\)\s*$", "", s, flags=re.I | re.MULTILINE)
        if s == orig:
            break
    s = re.sub(r"(?m)^\s*%\s*BITSAT_MCQ:\s*[a-d]\s*$\s*", "", s, flags=re.I)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.rstrip() + ("\n" if s else "")


def answer_from_tex(tex: str) -> str:
    m = re.search(r"\\paragraph\{Answer:\}\s*\\textbf\{\((\d+)\)\}", tex)
    if m:
        idx = int(m.group(1))
        if 1 <= idx <= 4:
            return "abcd"[idx - 1]
    m2 = re.search(r"\\boxed\{[^}]*\\text\{Answer:\s*\(([a-d])\)\}[^}]*\}", tex, re.I | re.DOTALL)
    if m2:
        return m2.group(1).lower()
    m3 = re.search(r"Answer:\s*\(([a-d])\)", tex, re.I)
    if m3:
        return m3.group(1).lower()
    m4 = re.search(r"\\text\{Answer:\s*\(([a-d])\)\}", tex, re.I)
    if m4:
        return m4.group(1).lower()
    return "?"


def resolve_mcq_letter(tex: str) -> str:
    """Prefer v2 machine tag `% BITSAT_MCQ: a` (last line); else legacy patterns in answer_from_tex."""
    m = re.search(r"(?m)^\s*%\s*BITSAT_MCQ:\s*([a-d])\s*$", tex, re.I)
    if m:
        return m.group(1).lower()
    m2 = re.search(r"(?m)^\s*%\s*BITSAT_MCQ:\s*([a-d])\s*", tex, re.I)
    if m2:
        return m2.group(1).lower()
    return answer_from_tex(tex)


def latex_title_escape(s: str) -> str:
    """Escape characters that break \\title{...} in LaTeX."""
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("_", "\\_")
        .replace("#", "\\#")
    )


def build_pdf_tex(
    questions: list[dict[str, Any]],
    solutions: dict[int, str],
    bitsat_dir: Path,
    out_tex: Path,
    *,
    model_line: str | None = None,
    compact: bool = True,
    mcq_letters: dict[int, str] | None = None,
) -> None:
    img_dir_rel = os.path.relpath(bitsat_dir / "images", out_tex.parent)
    if compact:
        doccls = "\\documentclass[10pt]{article}\n"
        geom = "\\usepackage[margin=0.65in]{geometry}\n"
        q_vspace = "\\vspace{0.35em}\n"
        sol_top = "\\vspace{0.85em}\n"
        parskip = "\\setlength{\\parskip}{0.22em}\n"
        between_q = "\\medskip\n"
        sol_vspace = "\\vspace{0.35em}\n"
    else:
        doccls = "\\documentclass[11pt]{article}\n"
        geom = "\\usepackage[margin=0.8in]{geometry}\n"
        q_vspace = "\\vspace{0.5em}\n"
        sol_top = "\\vspace{2.25em}\n"
        parskip = "\\setlength{\\parskip}{0.45em}\n"
        between_q = "\\bigskip\\bigskip\n"
        sol_vspace = "\\vspace{0.5em}\n"

    lines: list[str] = [
        doccls,
        geom,
        "\\usepackage[utf8]{inputenc}\n",
        "\\usepackage[T1]{fontenc}\n",
        "\\usepackage{amsmath,amssymb,bm}\n",
        "\\usepackage{mathtools}\n",
        "\\usepackage{ragged2e}\n",
        "\\usepackage[shortlabels]{enumitem}\n",
        "\\usepackage{graphicx}\n",
        "\\usepackage{fancyhdr}\n",
        f"\\graphicspath{{{{{img_dir_rel}/}}}}\n",
        "\\setlength{\\parindent}{0pt}\n",
        "\\setlist{itemsep=0.35em, parsep=0.25em, topsep=0.35em}\n",
        "\\allowdisplaybreaks\n",
        "\n",
        "\\pagestyle{fancy}\n",
        "\\fancyhf{}\n",
        "\\fancyhead[C]{\\textbf{BITSAT --- Selected Solutions}}\n",
        "\\fancyfoot[C]{\\thepage}\n",
        "\\renewcommand{\\headrulewidth}{0.4pt}\n",
        "\n",
        "\\newcommand{\\questionbox}[1]{#1}\n",
        "\\newcommand{\\solutionbox}[1]{#1}\n",
        "\n",
        "\\title{\\textbf{BITSAT --- Selected Solutions}\\\\[0.2em]\\small "
        + latex_title_escape(model_line or "Gemini + DeepSeek layout")
        + "}\n",
        "\\author{}\n",
        "\\date{}\n",
        "\\begin{document}\n",
        "\\maketitle\n",
        "\\thispagestyle{fancy}\n",
    ]
    if compact:
        lines.append("\\small\n")
    lines.append("\n")

    for qi, q in enumerate(questions):
        n = q["n"]
        stem_tex = latex_for_text_with_images(q["stem_raw"], bitsat_dir, width=STEM_FIGURE_WIDTH)
        oa = format_option(q["options"][0], bitsat_dir)
        ob = format_option(q["options"][1], bitsat_dir)
        oc = format_option(q["options"][2], bitsat_dir)
        od = format_option(q["options"][3], bitsat_dir)

        sol_body = solutions.get(n, "Solution could not be generated.")
        # Do not re-run md_to_latex here: it is already applied when saving q*.tex; a second
        # pass breaks \\begin{align*}...\\end{align*} (italic regex spans from align* to end*).
        answer_letter = resolve_mcq_letter(sol_body) if n in solutions else "?"
        if q.get("answer_key"):
            answer_letter = q["answer_key"]
        elif mcq_letters is not None and n in mcq_letters:
            answer_letter = mcq_letters[n]
        sol_clean = strip_answer_paragraph(strip_v2_boxed_answer_footer(sol_body))

        lines.append(f"\\section*{{Question {n}}}\n")
        lines.append("\\questionbox{%\n")
        lines.append(f"{stem_tex}\n\n")
        lines.append(q_vspace)
        lines.append("\\begin{tabular}{@{}p{0.45\\linewidth}p{0.45\\linewidth}@{}}\n")
        lines.append(f"\\textbf{{(a)}} {oa} & \\textbf{{(b)}} {ob} \\\\\n")
        lines.append(f"\\textbf{{(c)}} {oc} & \\textbf{{(d)}} {od} \\\\\n")
        lines.append("\\end{tabular}\n")
        lines.append("}\n\n")
        lines.append(sol_top)

        lines.append("\\solutionbox{%\n")
        if compact:
            lines.append(
                f"{{\\normalsize\\textbf{{Solution}}\\quad\\textbf{{Ans.\\ ({answer_letter})}}}}\n"
            )
        else:
            lines.append(
                f"{{\\Large\\textbf{{Solution}}\\quad\\textbf{{Ans.\\ ({answer_letter})}}}}\n"
            )
        lines.append(sol_vspace)
        lines.append("\\begingroup\n")
        lines.append("\\sloppy\n")
        lines.append("\\RaggedRight\n")
        lines.append("\\setlength{\\leftskip}{0pt}\n")
        lines.append("\\setlength{\\rightskip}{0pt}\n")
        lines.append(parskip)
        lines.append("\\setlength{\\emergencystretch}{2.5em}\n")
        if compact:
            lines.append("\\footnotesize\n")
        lines.append("\\begin{flushleft}\n")
        lines.append(sol_clean)
        lines.append("\\end{flushleft}\n")
        lines.append("\\endgroup\n")
        lines.append("}\n\n")
        if qi + 1 < len(questions):
            lines.append(between_q)

    lines.append("\\end{document}\n")
    out_tex.write_text("".join(lines), encoding="utf-8")


def validate_latex_fragment(body: str, out_dir: Path, bitsat_dir: Path) -> tuple[bool, str]:
    """Try-compile a solution fragment inside a minimal document. Returns (ok, error_snippet)."""
    import tempfile

    img_dir_rel = os.path.relpath(bitsat_dir / "images", out_dir)
    wrapper = (
        "\\documentclass[11pt]{article}\n"
        "\\usepackage{amsmath,amssymb,bm,mathtools,graphicx}\n"
        "\\usepackage[shortlabels]{enumitem}\n"
        "\\usepackage{ragged2e}\n"
        f"\\graphicspath{{{{{img_dir_rel}/}}}}\n"
        "\\begin{document}\n"
        + body
        + "\n\\end{document}\n"
    )
    tmp = out_dir / "_validate_tmp.tex"
    try:
        tmp.write_text(wrapper, encoding="utf-8")
        r = subprocess.run(
            [
                "pdflatex",
                "-interaction=nonstopmode",
                "-halt-on-error",
                f"-output-directory={out_dir}",
                tmp.name,
            ],
            cwd=str(out_dir),
            capture_output=True,
            text=True,
            timeout=30,
        )
        if r.returncode == 0:
            return True, ""
        log = r.stdout or ""
        err_lines = [l for l in log.splitlines() if l.startswith("!")]
        snippet = "\n".join(err_lines[:5]) if err_lines else log[-500:]
        return False, snippet
    except subprocess.TimeoutExpired:
        return False, "pdflatex timed out"
    except Exception as e:
        return False, repr(e)
    finally:
        for ext in (".tex", ".aux", ".log", ".pdf"):
            p = out_dir / f"_validate_tmp{ext}"
            if p.is_file():
                try:
                    p.unlink()
                except OSError:
                    pass


def run_pdflatex(out_dir: Path, tex_name: str) -> int:
    tex = out_dir / tex_name
    if not tex.is_file():
        print(f"No {tex}", file=sys.stderr)
        return 1
    for pass_num in range(2):
        r = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate Gemini solutions for selected BITSAT questions")
    ap.add_argument("--questions", nargs="+", type=int, required=True, help="Question numbers to solve")
    ap.add_argument("--bitsat-dir", type=Path, default=project_root() / "bitsat")
    ap.add_argument(
        "--questions-txt",
        type=Path,
        default=None,
        help=(
            "Read question blocks from this file (e.g. bitsat_questions_only.txt) instead of "
            "BITSAT_DIR/bitsat.txt. Stems/options only — no bank solutions or answer keys."
        ),
    )
    ap.add_argument(
        "--spacious-pdf",
        action="store_true",
        help="Larger fonts and spacing in the PDF (default is compact).",
    )
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--out-name", type=str, default="selected_solutions")
    ap.add_argument("--no-pdf", action="store_true")
    ap.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Parallel workers (each runs solve+format for one question). Default 8; use >= #questions for full parallelism.",
    )
    ap.add_argument(
        "--allow-no-deepseek",
        action="store_true",
        help="If OPEN_ROUTER_API_KEY and DEEPSEEK_API_KEY are both missing, skip format pass",
    )
    ap.add_argument(
        "--skip-format",
        action="store_true",
        help="Skip OpenRouter/DeepSeek even if keys exist (fastest: Gemini only)",
    )
    ap.add_argument(
        "--model",
        default=None,
        help="Gemini model id (default: GEMINI_MODEL env or gemini-2.5-flash)",
    )
    ap.add_argument(
        "--v2-math-workflow",
        action="store_true",
        help=(
            "For math questions only: use the split v2 prompt (Gemini pedagogy draft → "
            "DeepSeek/OpenRouter LaTeX QA). Pair with GEMINI_MODEL=gemini-3-flash-preview. "
            "Requires OPEN_ROUTER_API_KEY or DEEPSEEK_API_KEY for stage 2."
        ),
    )
    ap.add_argument(
        "--reuse-existing",
        action="store_true",
        help="If out_dir/qNNN.tex exists, skip API for that question (saves time/cost). "
        "Use --regenerate N ... to force fresh API calls for failed items.",
    )
    ap.add_argument(
        "--regenerate",
        nargs="*",
        type=int,
        default=(),
        metavar="N",
        help="Always call API for these question numbers (overrides --reuse-existing).",
    )
    args = ap.parse_args()

    bitsat_dir = args.bitsat_dir.resolve()
    out_dir = (args.out_dir or (bitsat_dir / "solution_gemini")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.questions_txt is not None:
        txt_path = args.questions_txt.resolve()
        source_label = str(txt_path)
    else:
        txt_path = bitsat_dir / "bitsat.txt"
        source_label = "bitsat.txt"
    raw = txt_path.read_text(encoding="utf-8", errors="replace")
    blocks = parse_blocks(raw)

    target_set = set(args.questions)
    block_map: dict[int, str] = {}
    for block in blocks:
        qm = re.search(r"Question\s*\[(\d+)\]", block)
        if qm:
            n = int(qm.group(1))
            if n in target_set:
                block_map[n] = block

    missing = target_set - set(block_map.keys())
    if missing:
        print(f"Warning: questions not found in {source_label}: {sorted(missing)}", file=sys.stderr)

    question_data: list[dict[str, Any]] = []
    parsed_for_api: list[dict[str, Any]] = []
    use_questions_only = args.questions_txt is not None
    for n in sorted(block_map.keys()):
        if use_questions_only:
            qstem = parse_question_stem_options(block_map[n], bitsat_dir)
            if qstem:
                question_data.append(qstem)
        else:
            qfull = parse_question_block_full(block_map[n], bitsat_dir)
            if qfull:
                question_data.append(qfull)
        parsed = parse_question_only(block_map[n], bitsat_dir)
        if parsed:
            parsed_for_api.append(parsed)

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Set GEMINI_API_KEY in .env", file=sys.stderr)
        return 1
    model = (args.model or os.environ.get("GEMINI_MODEL") or "gemini-2.5-flash").strip()
    model = model.strip('"').strip("'")

    fmt_cfg = load_formatter_config()
    if args.skip_format:
        fmt_cfg = None
    if not fmt_cfg and not args.allow_no_deepseek and not args.skip_format:
        print(
            "Set OPEN_ROUTER_API_KEY (recommended: DeepSeek via OpenRouter) or DEEPSEEK_API_KEY "
            "for the LaTeX format pass after Gemini. Or pass --allow-no-deepseek or --skip-format.",
            file=sys.stderr,
        )
        return 1

    regenerate_set = set(args.regenerate or ())
    to_generate: list[dict[str, Any]] = []
    solutions: dict[int, str] = {}
    mcq_letters: dict[int, str] = {}
    reused_nums: list[int] = []

    for p in parsed_for_api:
        n = p["question_num"]
        qf = out_dir / f"q{n:03d}.tex"
        if args.reuse_existing and n not in regenerate_set:
            cached_body = load_cached_solution_body(qf)
            if cached_body is not None:
                subj = detect_subject(block_map[n])
                v2m = bool(args.v2_math_workflow and subj == "math")
                body = normalize_solution_body(
                    cached_body,
                    bitsat_dir,
                    v2_math=v2m,
                )
                if v2m:
                    mcq_letters[n] = resolve_mcq_letter(body)
                    body = strip_v2_boxed_answer_footer(body)
                solutions[n] = body
                reused_nums.append(n)
                continue
        to_generate.append(p)

    if reused_nums:
        print(
            f"Reused {len(reused_nums)} solution(s) from disk (no API): {sorted(reused_nums)}",
            file=sys.stderr,
        )
    if regenerate_set:
        print(f"Forcing API regenerate for: {sorted(regenerate_set)}", file=sys.stderr)

    n_q = len(parsed_for_api)
    n_new = len(to_generate)
    pool = max(1, min(args.workers, n_new)) if n_new else 1
    print(
        f"API: generating {n_new} / {n_q} question(s) using {model} ({pool} parallel pipelines)...",
        file=sys.stderr,
    )
    if n_new == 0:
        print("  (no new API calls — only rebuilding PDF from cached q*.tex)", file=sys.stderr)

    deepseek_ok = 0
    deepseek_err = 0
    with ThreadPoolExecutor(max_workers=pool) as ex:
        futs = {
            ex.submit(
                solve_and_format_one,
                p,
                bitsat_dir=bitsat_dir,
                out_dir=out_dir,
                api_key=api_key,
                model=model,
                fmt_cfg=fmt_cfg,
                v2_math=args.v2_math_workflow,
            ): p["question_num"]
            for p in to_generate
        }
        for fut in as_completed(futs):
            n = futs[fut]
            rec = fut.result()
            if rec["status"] == "ok":
                body = rec["body"]
                deepseek_used = bool(rec.get("formatted"))
                if deepseek_used:
                    deepseek_ok += 1
                    prov = fmt_cfg.get("provider", "?") if fmt_cfg else "?"
                    print(f"  Format OK Q{n} ({prov})", flush=True)

                solutions[n] = body
                ml = rec.get("mcq_letter")
                if ml is not None:
                    mcq_letters[n] = ml
                qf = out_dir / f"q{n:03d}.tex"
                stem_imgs: list = []
                for p in parsed_for_api:
                    if p["question_num"] == n:
                        stem_imgs = p["question_image_paths"]
                        break
                fmt_note = "formatter LLM" if deepseek_used else "Gemini only"
                qf.write_text(
                    f"% Question {n} — {model} ({fmt_note})\n"
                    f"% Stem images: {len(stem_imgs)}\n\n"
                    + body
                    + "\n",
                    encoding="utf-8",
                )
                subj = rec.get("subject", "?")
                print(f"  OK Q{n} [{subj}]", flush=True)
            else:
                print(f"  ERR Q{n}: {rec.get('error', 'unknown')}", file=sys.stderr)

    n_solved = len(solutions)
    n_reused = len(reused_nums)
    if fmt_cfg and n_new > 0 and deepseek_ok == n_new:
        tag = "OpenRouter" if fmt_cfg.get("provider") == "openrouter" else "DeepSeek"
        title_line = f"{model} + {tag} layout"
    elif fmt_cfg and n_new > 0 and deepseek_ok == 0:
        title_line = f"{model} (Gemini only; formatter failed)"
    elif fmt_cfg and n_new > 0:
        title_line = f"{model} + partial format ({deepseek_ok}/{n_new} ok)"
    else:
        title_line = f"{model} (Gemini only)"
    if n_reused and n_new:
        title_line += f" — {n_reused} from cache"
    elif n_reused and not n_new:
        title_line = f"{model} — all {n_reused} from cache (no API)"

    out_tex = out_dir / f"{args.out_name}.tex"
    build_pdf_tex(
        question_data,
        solutions,
        bitsat_dir,
        out_tex,
        model_line=title_line,
        compact=not args.spacious_pdf,
        mcq_letters=mcq_letters or None,
    )
    print(f"Wrote {out_tex}", file=sys.stderr)

    if not args.no_pdf:
        rc = run_pdflatex(out_dir, out_tex.name)
        if rc != 0:
            return rc
        pdf_path = out_dir / f"{args.out_name}.pdf"
        print(f"\nDone! PDF at: {pdf_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
