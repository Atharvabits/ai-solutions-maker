#!/usr/bin/env python3
"""
Generate LaTeX solutions for BITSAT (bitsat.txt + bitsat/images/) via Gemini.

Parses each block only up to [solution] — never loads bundled worked solutions.
Question stem images are sent to the model; optional figures in the stem are included.

Environment: GEMINI_API_KEY, GEMINI_MODEL (e.g. gemini-3.1-pro-preview).

Example:
  python bitsat_latex_solutions.py --all --resume --workers 16
  python bitsat_latex_solutions.py --gen-start 1 --gen-end 20 --workers 12
  python bitsat_latex_solutions.py --questions-only-pdf

Speed: use parallel API calls (--workers, default 16). For cheaper/faster models set
  GEMINI_MODEL=gemini-2.5-flash
in .env (large throughput vs a single heavy pro model).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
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
    DEFAULT_MODEL,
    build_multimodal_parts,
    generate_with_retry,
    ordered_image_paths,
    parse_blocks,
    project_root,
    text_from_gemini_response,
)

PROMPT_LATEX = """You are solving a BITSAT-style multiple-choice question from the attached text and images.
The images (if any) belong to the question stem — use them as part of the problem statement.
Solve completely on your own. Do not assume access to any separate official solution.

Output requirements:
- Return ONLY a LaTeX fragment (no preamble, no \\documentclass). The document already loads amsmath, amssymb, bm, geometry.
- Use align*, gather*, or aligned for multi-line math.
- Use \\( \\) or \\[ \\] for math. Prefer standard LaTeX math symbols (ASCII-only control sequences).
- State the final choice as:
  \\paragraph{Answer:} \\textbf{(N)}
  where N is 1, 2, 3, or 4 matching the option numbers (1)–(4).
- Do not use markdown code fences. No commentary outside LaTeX."""


def escape_latex_comment_chars(s: str) -> str:
    """Unescaped % starts comments in LaTeX. Do not double-escape existing \\%."""
    return re.sub(r"(?<!\\)%", r"\%", s)


def escape_latex_option_brackets(s: str) -> str:
    """[option N] and [singlecorrect] can confuse LaTeX's optional-arg parsing."""
    s = re.sub(r"\[option\s*(\d+)\]", r"{[}option \1{]}", s)
    s = re.sub(r"\[singlecorrect\]", r"{[}singlecorrect{]}", s)
    return s


def latex_includegraphics_for_figures(
    qtext_with_placeholders: str,
    image_paths: list[Path],
    *,
    graphics_dir_relpath: str,
) -> str:
    parts = qtext_with_placeholders.split("[figure]")
    if len(parts) != len(image_paths) + 1:
        return escape_latex_comment_chars(
            qtext_with_placeholders.replace("[figure]", "[missing figure]")
        )
    out: list[str] = []
    for i, chunk in enumerate(parts):
        out.append(escape_latex_option_brackets(escape_latex_comment_chars(chunk)))
        if i < len(image_paths):
            p = image_paths[i]
            rel = f"{graphics_dir_relpath.rstrip('/')}/{p.name}"
            out.append(
                "\n\\begin{center}\n"
                f"\\includegraphics[width=0.88\\linewidth]{{{rel}}}\n"
                "\\end{center}\n"
            )
    return "".join(out)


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


# Phrases Gemini returns when the stem was empty or unusable (exclude from PDFs).
_STUB_NEEDLES = (
    "missing from the input",
    "missing from the prompt",
    "cannot be provided",
    "no question provided",
    "placeholder answer is provided",
    "default placeholder to satisfy",
    "n/a - question content missing",
    "the question text and options are missing",
    "question text and images are missing",
    "question content (text and images) is missing",
    "question content is missing",
    "cannot solve the problem without the provided content",
    "error: the question text and images are missing",
    "error: the question text, images, and options are missing",
    "question statement and any associated",
    "without the problem content, it is impossible",
    "arbitrary due to the missing problem statement",
    "option (1) is chosen as a default placeholder",
)


def stem_has_substantive_content(parsed: dict[str, Any]) -> bool:
    """True if bitsat stem has real text/options/figures (not empty shell like Q140–142)."""
    if parsed.get("question_image_paths"):
        return True
    raw = parsed.get("question_raw", "")
    s = re.sub(
        r"^\s*Question\s*\[\d+\]\s*\[[^\]]*\]\s*",
        "",
        raw,
        flags=re.I | re.MULTILINE,
    )
    s = re.sub(r"<img[^>]+>", "", s, flags=re.I)
    body: list[str] = []
    for line in s.splitlines():
        t = line.strip()
        if re.match(r"^\[option\s*\d+\]\s*$", t, re.I):
            continue
        if t == "[figure]":
            body.append("FIG")
            continue
        if t:
            body.append(t)
    merged = "".join(body)
    compact = re.sub(r"\s+", "", merged)
    return len(compact) >= 20


def solution_tex_is_stub(path: Path) -> bool:
    """Gemini placeholder when no real question was available."""
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return True
    lines: list[str] = []
    for line in raw.splitlines():
        if line.strip().startswith("%"):
            continue
        lines.append(line)
    text = "\n".join(lines).lower()
    return any(n in text for n in _STUB_NEEDLES)


def include_in_solutions_bundle(parsed: dict[str, Any], qf: Path) -> bool:
    """Include in solutions_all / hybrid only when stem and solution are usable."""
    if not qf.is_file():
        return False
    if not stem_has_substantive_content(parsed):
        return False
    if solution_tex_is_stub(qf):
        return False
    return True


def list_included_questions_in_order(
    blocks: list[str],
    bitsat_dir: Path,
    out_dir: Path,
    q_lo: int,
    q_hi: int,
) -> list[dict[str, Any]]:
    """Same ordered list as \\texttt{solutions_all.tex}: filter + bitsat.txt block order."""
    out: list[dict[str, Any]] = []
    for block in blocks:
        parsed = parse_question_only(block, bitsat_dir)
        if not parsed:
            continue
        n = parsed["question_num"]
        if n < q_lo or n > q_hi:
            continue
        qf = out_dir / f"q{n:03d}.tex"
        if not include_in_solutions_bundle(parsed, qf):
            continue
        out.append(parsed)
    return out


def blocks_by_question_num(blocks: list[str]) -> dict[int, str]:
    m: dict[int, str] = {}
    for block in blocks:
        qm = re.search(r"Question\s*\[(\d+)\]", block)
        if qm:
            m[int(qm.group(1))] = block
    return m


def answer_letter_from_block_or_qtex(block: str, qf: Path) -> str:
    """Official (a)--(d) from bitsat \\texttt{answerkey}, else from \\texttt{\\paragraph{Answer:}} in q.tex."""
    m = re.search(r"answerkey\s*-\s*\(([a-d])\)", block, re.I)
    if m:
        return m.group(1).lower()
    return answer_letter_from_q_tex_file(qf)


def answer_letter_from_q_tex_file(qf: Path) -> str:
    try:
        tex = qf.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "?"
    body: list[str] = []
    for line in tex.splitlines():
        if line.strip().startswith("%"):
            continue
        body.append(line)
    text = " ".join(body)
    m = re.search(r"\x5cparagraph\{Answer:\}\s*\x5ctextbf\{\((\d+)\)\}", text)
    if m:
        idx = int(m.group(1))
        if 1 <= idx <= 4:
            return "abcd"[idx - 1]
    m = re.search(r"\x5cparagraph\{Answer:\}\s*\x5ctextbf\{\(([a-d])\)\}", text, re.I)
    if m:
        return m.group(1).lower()
    return "?"


def strip_solution_answer_paragraph(tex: str) -> str:
    r"""Remove trailing Gemini footer ``\paragraph{Answer:} \textbf{(...)}`` from solution body."""
    # Braces are ``\paragraph{Answer:}`` (colon inside braces), not ``\paragraph{Answer}:``.
    tex = re.sub(
        r"^\s*\x5cparagraph\{Answer:\}\s*\x5ctextbf\{[^}]*\}\s*$",
        "",
        tex,
        flags=re.MULTILINE,
    )
    tex = re.sub(r"\n{3,}", "\n\n", tex)
    return tex.rstrip() + "\n"


def solution_tex_readability_pass(tex: str) -> str:
    """
    Strip odd control characters; add \\displaystyle to the first heavy inline math on each line
    (\\frac / \\left) so fractions are readable in the PDF.
    """
    tex = tex.replace("\x1c", "").replace("\ufeff", "")
    out: list[str] = []
    for line in tex.splitlines(keepends=True):
        if line.lstrip().startswith("%"):
            out.append(line)
            continue
        if "\\displaystyle" in line:
            out.append(line)
            continue
        if "\\(" not in line:
            out.append(line)
            continue
        if "\\frac" in line or "\\left" in line or "\\begin{align" in line:
            line = line.replace("\\(", "\\(\\displaystyle ", 1)
        out.append(line)
    return "".join(out)


def problem_latex_abcd_tabular(block: str, bitsat_dir: Path) -> str | None:
    """
    Stem + (a)--(d) in two columns, matching bitsat_all_questions PDF layout.
    Returns None if parsing fails (caller falls back to raw stem LaTeX).
    """
    from bitsat_all_questions_pdf import format_option, format_stem, parse_question_block

    p = parse_question_block(block, bitsat_dir)
    if not p:
        return None
    stem_tex = format_stem(p["stem_raw"], bitsat_dir)
    oa, ob, oc, od = (format_option(p["options"][i], bitsat_dir) for i in range(4))
    return (
        f"{stem_tex}\n\n"
        "\\vspace{0.5em}\n"
        "\\begin{tabular}{@{}p{0.47\\linewidth}p{0.47\\linewidth}@{}}\n"
        f"(a) {oa} & (b) {ob} \\\\\n"
        f"(c) {oc} & (d) {od} \\\\\n"
        "\\end{tabular}\n"
    )


def run_latex_solution(
    client: genai.Client,
    model: str,
    parsed: dict[str, Any],
    bitsat_dir: Path,
) -> str:
    parts = build_multimodal_parts(
        PROMPT_LATEX + "\n\n",
        parsed["question_raw"],
        bitsat_dir,
    )
    config = types.GenerateContentConfig(temperature=0.2)
    resp = generate_with_retry(client, model, parts, config)
    return text_from_gemini_response(resp)


# Thread-local client: one genai.Client per worker (avoids sharing one client across threads).
_tls = threading.local()


def _thread_client(api_key: str) -> genai.Client:
    c = getattr(_tls, "client", None)
    if c is None:
        _tls.client = genai.Client(api_key=api_key)
    return c


def _generate_one(
    api_key: str,
    model: str,
    bitsat_dir: Path,
    parsed: dict[str, Any],
) -> dict[str, Any]:
    n = parsed["question_num"]
    client = _thread_client(api_key)
    try:
        latex_body = run_latex_solution(client, model, parsed, bitsat_dir)
        return {
            "question_num": n,
            "model": model,
            "status": "ok",
            "latex": latex_body[:8000],
            "body": latex_body,
        }
    except Exception as e:
        return {
            "question_num": n,
            "model": model,
            "status": "error",
            "error": repr(e),
        }


def max_question_in_blocks(blocks: list[str], bitsat_dir: Path) -> int:
    m = 0
    for block in blocks:
        p = parse_question_only(block, bitsat_dir)
        if p:
            m = max(m, p["question_num"])
    return m


def count_included_question_tex(
    blocks: list[str],
    bitsat_dir: Path,
    out_dir: Path,
    q_lo: int,
    q_hi: int,
) -> int:
    """How many blocks pass include_in_solutions_bundle (same rule as master PDF)."""
    return len(list_included_questions_in_order(blocks, bitsat_dir, out_dir, q_lo, q_hi))


def build_master_tex(
    blocks: list[str],
    bitsat_dir: Path,
    out_dir: Path,
    q_lo: int,
    q_hi: int,
    master_name: str = "solutions_all.tex",
) -> Path:
    """Problem (stem + (a)--(d) tabular) + Solution with correct option first, then \\input q.tex."""
    included = list_included_questions_in_order(blocks, bitsat_dir, out_dir, q_lo, q_hi)
    total = len(included)
    by_num = blocks_by_question_num(blocks)
    lines: list[str] = [
        "\\documentclass[11pt]{article}\n",
        "\\usepackage[margin=1in]{geometry}\n",
        "\\usepackage[utf8]{inputenc}\n",
        "\\usepackage[T1]{fontenc}\n",
        "\\usepackage{amsmath,amssymb,bm}\n",
        "\\usepackage{mathtools}\n",
        "\\usepackage{ragged2e}\n",
        "\\usepackage{enumitem}\n",
        "\\usepackage{graphicx}\n",
        "\\usepackage{tikz}\n",
        "\\graphicspath{{../images/}}\n",
        "\\setlength{\\parindent}{0pt}\n",
        "\\setlist{itemsep=0.35em, parsep=0.25em, topsep=0.35em}\n",
        "\\allowdisplaybreaks\n",
        f"\\title{{BITSAT --- full solutions --- {total} questions (numbered 1--{total})}}\n",
        "\\author{Options (a)--(d); correct option from bitsat answer key when present, "
        "else from the Gemini \\texttt{Answer} line in each \\texttt{qNNN.tex}. "
        "Original BITSAT numbers in \\texttt{\\%} comments.}\n",
        "\\date{}\n",
        "\\begin{document}\n",
        "\\maketitle\n",
        "\\tableofcontents\n",
        "\\newpage\n",
    ]
    for serial, parsed in enumerate(included, start=1):
        n = parsed["question_num"]
        block = by_num.get(n)
        lines.append(f"% Original BITSAT question {n} (file q{n:03d}.tex)\n")
        lines.append(f"\\section{{Question {serial}}}\n")
        lines.append("\\subsection*{Problem}\n")
        prob = None
        if block:
            prob = problem_latex_abcd_tabular(block, bitsat_dir)
        if not prob:
            prob = latex_includegraphics_for_figures(
                parsed["question_with_placeholders"],
                parsed["question_image_paths"],
                graphics_dir_relpath="../images",
            )
        lines.append(prob.strip() + "\n\n")
        qf = out_dir / f"q{n:03d}.tex"
        letter = answer_letter_from_block_or_qtex(block or "", qf)
        lines.append("\\subsection*{Solution}\n")
        lines.append(
            f"\\noindent\\textbf{{Correct option: ({letter})}}\\par\\vspace{{0.6em}}\n"
        )
        try:
            sol_raw = qf.read_text(encoding="utf-8", errors="replace")
        except OSError:
            sol_raw = ""
        sol_body = solution_tex_readability_pass(strip_solution_answer_paragraph(sol_raw))
        lines.append("\\begingroup\n")
        lines.append("\\sloppy\n")
        lines.append("\\RaggedRight\n")
        lines.append("\\setlength{\\parskip}{0.45em}\n")
        lines.append("\\setlength{\\emergencystretch}{2.5em}\n")
        lines.append(sol_body)
        lines.append("\\endgroup\n")

    lines.append("\\end{document}\n")
    master = out_dir / master_name
    master.write_text("".join(lines), encoding="utf-8")
    return master


def build_questions_only_tex(
    blocks: list[str],
    bitsat_dir: Path,
    out_dir: Path,
    q_lo: int,
    q_hi: int,
    master_name: str = "questions_bitsat.tex",
) -> Path:
    """Same question set and order as solutions_all.tex; stems only (no \\input solutions)."""
    included = list_included_questions_in_order(blocks, bitsat_dir, out_dir, q_lo, q_hi)
    total = len(included)
    lines: list[str] = [
        "\\documentclass[11pt]{article}\n",
        "\\usepackage[margin=1in]{geometry}\n",
        "\\usepackage[utf8]{inputenc}\n",
        "\\usepackage[T1]{fontenc}\n",
        "\\usepackage{amsmath,amssymb,bm}\n",
        "\\usepackage{graphicx}\n",
        "\\graphicspath{{../images/}}\n",
        f"\\title{{BITSAT --- questions only --- {total} items (numbered 1--{total})}}\n",
        "\\author{Serial sections match \\texttt{solutions\\_all.pdf}; original BITSAT numbers in "
        "\\texttt{\\%} comments. Stems from \\texttt{bitsat/bitsat.txt} (before \\texttt{[solution]}).}\n",
        "\\date{}\n",
        "\\begin{document}\n",
        "\\maketitle\n",
        "\\tableofcontents\n",
        "\\newpage\n",
    ]
    serial = 0
    for block in blocks:
        parsed = parse_question_only(block, bitsat_dir)
        if not parsed:
            continue
        n = parsed["question_num"]
        if n < q_lo or n > q_hi:
            continue
        qf = out_dir / f"q{n:03d}.tex"
        if not include_in_solutions_bundle(parsed, qf):
            continue
        serial += 1
        lines.append(f"% Original BITSAT question {n} (file q{n:03d}.tex)\n")
        lines.append(f"\\section{{Question {serial}}}\n")
        prob = latex_includegraphics_for_figures(
            parsed["question_with_placeholders"],
            parsed["question_image_paths"],
            graphics_dir_relpath="../images",
        )
        lines.append(prob.strip() + "\n\n")

    lines.append("\\end{document}\n")
    master = out_dir / master_name
    master.write_text("".join(lines), encoding="utf-8")
    return master


def run_pdflatex(out_dir: Path, tex_name: str) -> int:
    tex = out_dir / tex_name
    if not tex.is_file():
        print(f"No {tex}", file=sys.stderr)
        return 1
    for pass_num in range(2):
        r = subprocess.run(
            [
                "pdflatex",
                "-interaction=nonstopmode",
                "-halt-on-error",
                f"-output-directory={out_dir}",
                tex.name,
            ],
            cwd=str(out_dir),
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            print(r.stdout[-4000:] if r.stdout else "", file=sys.stderr)
            print(r.stderr[-2000:] if r.stderr else "", file=sys.stderr)
            return r.returncode
    pdf = out_dir / (tex.stem + ".pdf")
    print(f"PDF: {pdf}", file=sys.stderr)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Gemini LaTeX solutions for bitsat.txt (no bundled solutions read)"
    )
    ap.add_argument("--bitsat-dir", type=Path, default=project_root() / "bitsat")
    ap.add_argument("--gen-start", type=int, default=1)
    ap.add_argument(
        "--gen-end",
        type=int,
        default=0,
        help="Last question (inclusive). Use 0 with --all to include every question.",
    )
    ap.add_argument(
        "--all",
        action="store_true",
        help="Generate for all questions in bitsat.txt (overrides --gen-end to max)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Default: bitsat/solution_gemini",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Skip API call if qNNN.tex already exists and is non-empty",
    )
    ap.add_argument(
        "--no-pdf",
        action="store_true",
        help="Do not run pdflatex after writing master .tex",
    )
    ap.add_argument(
        "--master-only",
        action="store_true",
        help="Only rebuild solutions_all.tex and PDF from existing q*.tex",
    )
    ap.add_argument(
        "--questions-only-pdf",
        action="store_true",
        help="Build questions_bitsat.tex/pdf: bitsat stems only, same Q# set as solutions_all (where qNNN.tex exists)",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=16,
        metavar="N",
        help="Parallel Gemini requests (default: 16). Reduce if you hit 429 rate limits.",
    )
    args = ap.parse_args()

    bitsat_dir = args.bitsat_dir.resolve()
    out_dir = (args.out_dir or (bitsat_dir / "solution_gemini")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    txt_path = bitsat_dir / "bitsat.txt"
    if not txt_path.is_file():
        print(f"Missing {txt_path}", file=sys.stderr)
        return 1

    raw = txt_path.read_text(encoding="utf-8", errors="replace")
    blocks = parse_blocks(raw)
    q_max = max_question_in_blocks(blocks, bitsat_dir)

    if args.all:
        g_end = q_max
    else:
        g_end = args.gen_end if args.gen_end > 0 else q_max

    g_start = args.gen_start

    if args.questions_only_pdf:
        qtex = build_questions_only_tex(blocks, bitsat_dir, out_dir, g_start, g_end)
        print(f"Wrote {qtex}", file=sys.stderr)
        if not args.no_pdf:
            return run_pdflatex(out_dir, qtex.name)
        return 0

    if args.master_only:
        master = build_master_tex(blocks, bitsat_dir, out_dir, g_start, g_end)
        print(f"Wrote {master}", file=sys.stderr)
        if not args.no_pdf:
            return run_pdflatex(out_dir, master.name)
        return 0

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Set GEMINI_API_KEY", file=sys.stderr)
        return 1

    model = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)

    jsonl_path = out_dir / "gemini_latex.jsonl"
    if not args.resume and jsonl_path.exists():
        jsonl_path.unlink()

    jobs: list[dict[str, Any]] = []
    for block in blocks:
        parsed = parse_question_only(block, bitsat_dir)
        if not parsed:
            continue
        n = parsed["question_num"]
        if n < g_start or n > g_end:
            continue

        qfile = out_dir / f"q{n:03d}.tex"
        if args.resume and qfile.is_file() and qfile.stat().st_size > 50:
            print(f"SKIP Q{n} (exists)", file=sys.stderr)
            continue
        jobs.append(parsed)

    workers = max(1, args.workers)
    print(
        f"Generating {len(jobs)} questions with {workers} parallel workers (model={model})…",
        file=sys.stderr,
    )

    results: list[dict[str, Any]] = []
    if jobs:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(_generate_one, api_key, model, bitsat_dir, p): p["question_num"]
                for p in jobs
            }
            for fut in as_completed(futs):
                n = futs[fut]
                try:
                    rec = fut.result()
                except Exception as e:
                    rec = {
                        "question_num": n,
                        "model": model,
                        "status": "error",
                        "error": repr(e),
                    }
                results.append(rec)
                tag = "OK" if rec.get("status") == "ok" else "ERR"
                print(f"{tag} Q{rec.get('question_num', n)}", flush=True)

        results.sort(key=lambda r: r.get("question_num", 0))
        job_by_num = {p["question_num"]: p for p in jobs}
        with jsonl_path.open("a", encoding="utf-8") as jf:
            for rec in results:
                n = rec["question_num"]
                if rec.get("status") == "ok" and "body" in rec:
                    latex_body = rec["body"]
                    qfile = out_dir / f"q{n:03d}.tex"
                    p = job_by_num[n]
                    qfile.write_text(
                        f"% Question {n} — {model} (stem-only; no bundled solution)\n"
                        f"% Stem images: {len(p['question_image_paths'])}\n\n"
                        + latex_body
                        + "\n",
                        encoding="utf-8",
                    )
                row = {k: v for k, v in rec.items() if k != "body"}
                jf.write(json.dumps(row, ensure_ascii=False) + "\n")

    master = build_master_tex(blocks, bitsat_dir, out_dir, g_start, g_end)
    print(f"Wrote {master}", file=sys.stderr)

    if not args.no_pdf:
        rc = run_pdflatex(out_dir, master.name)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
