#!/usr/bin/env python3
"""
Use DeepSeek API to reformat Gemini solution LaTeX for clean PDF rendering.
Fixes: cramped lines, inline math that should be display, missing line breaks.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(Path(__file__).resolve().parent / ".env", override=False)

_load_dotenv()

from bitsat_formatter_llm import format_latex_fragment, load_formatter_config
from bitsat_prompts import UNIFIED_DEEPSEEK_FORMAT_PROMPT


def reformat_with_deepseek(tex_body: str, question_num: int, cfg: dict) -> str:
    return format_latex_fragment(
        tex_body,
        question_num,
        system_prompt=UNIFIED_DEEPSEEK_FORMAT_PROMPT,
        cfg=cfg,
    )


def read_solution_body(tex_path: Path) -> str:
    raw = tex_path.read_text(encoding="utf-8", errors="replace")
    lines = []
    for line in raw.splitlines():
        if line.strip().startswith("%"):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def graphicspath_relative(sol_dir: Path) -> str:
    """Relative path from sol_dir to bitsat/images/."""
    s = sol_dir.resolve()
    for anc in [s, *s.parents]:
        img = anc / "images"
        if img.is_dir():
            return os.path.relpath(img, s).replace("\\", "/")
    return "../images"


def build_master_tex(
    questions: list[dict],
    solutions: dict[int, str],
    out_tex: Path,
    img_dir_rel: str,
    *,
    subtitle: str | None = None,
) -> None:
    lines = [
        "\\documentclass[11pt]{article}\n",
        "\\usepackage[margin=0.8in]{geometry}\n",
        "\\usepackage[utf8]{inputenc}\n",
        "\\usepackage[T1]{fontenc}\n",
        "\\usepackage{amsmath,amssymb,bm}\n",
        "\\usepackage{mathtools}\n",
        "\\usepackage{ragged2e}\n",
        "\\usepackage{enumitem}\n",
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
        "\\title{\\textbf{BITSAT --- Selected Solutions}\\\\[0.3em]\\large "
        + (subtitle or "Gemini + formatter layout")
        + "}\n",
        "\\author{}\n",
        "\\date{}\n",
        "\\begin{document}\n",
        "\\maketitle\n",
        "\\thispagestyle{fancy}\n",
        "\n",
    ]

    for qi, q in enumerate(questions):
        n = q["n"]
        sol = solutions.get(n, "Solution not available.")
        answer = q.get("answer_key", "?")

        lines.append(f"\\section*{{Question {n}}}\n")
        lines.append("\\questionbox{%\n")
        lines.append(q["stem_latex"] + "\n\n")
        lines.append("\\vspace{0.5em}\n")
        lines.append("\\begin{tabular}{@{}p{0.45\\linewidth}p{0.45\\linewidth}@{}}\n")
        lines.append(f"\\textbf{{(a)}} {q['opts'][0]} & \\textbf{{(b)}} {q['opts'][1]} \\\\\n")
        lines.append(f"\\textbf{{(c)}} {q['opts'][2]} & \\textbf{{(d)}} {q['opts'][3]} \\\\\n")
        lines.append("\\end{tabular}\n")
        lines.append("}\n\n")
        lines.append("\\vspace{2.25em}\n")

        lines.append("\\solutionbox{%\n")
        lines.append(
            f"{{\\Large\\textbf{{Solution}}}} \\hfill \\textbf{{Correct Answer: ({answer})}}\n\n"
        )
        lines.append("\\vspace{0.3em}\n\n")
        lines.append("\\begingroup\n")
        lines.append("\\sloppy\n")
        lines.append("\\RaggedRight\n")
        lines.append("\\setlength{\\parskip}{0.5em}\n")
        lines.append("\\setlength{\\emergencystretch}{2.5em}\n")
        sol_clean = re.sub(r"^\s*\\paragraph\{Answer:\}\s*\\textbf\{[^}]*\}\s*$", "", sol, flags=re.MULTILINE)
        sol_clean = re.sub(r"The final answer is.*$", "", sol_clean, flags=re.MULTILINE)
        sol_clean = re.sub(r"\n{3,}", "\n\n", sol_clean).strip()
        lines.append(sol_clean + "\n")
        lines.append("\\endgroup\n")
        lines.append("}\n\n")
        if qi + 1 < len(questions):
            lines.append("\\bigskip\\bigskip\n")

    lines.append("\\end{document}\n")
    out_tex.write_text("".join(lines), encoding="utf-8")


def run_pdflatex(out_dir: Path, tex_name: str) -> int:
    tex = out_dir / tex_name
    for _ in range(2):
        r = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
             f"-output-directory={out_dir}", tex.name],
            cwd=str(out_dir), capture_output=True, text=True,
        )
        if r.returncode != 0:
            print(r.stdout[-4000:] if r.stdout else "", file=sys.stderr)
            print(r.stderr[-2000:] if r.stderr else "", file=sys.stderr)
            return r.returncode
    print(f"PDF: {out_dir / (tex.stem + '.pdf')}", file=sys.stderr)
    return 0


def extract_question_data_from_master(tex_path: Path) -> list[dict]:
    """Parse the existing selected_solutions.tex to extract question blocks."""
    raw = tex_path.read_text(encoding="utf-8", errors="replace")
    questions = []
    pattern = re.compile(
        r"\\section\*\{Question (\d+)\}\s*\\questionbox\{%\s*(.*?)\\begin\{tabular\}.*?"
        r"\\textbf\{\(a\)\}\s*(.*?)\s*&\s*\\textbf\{\(b\)\}\s*(.*?)\s*\\\\\s*"
        r"\\textbf\{\(c\)\}\s*(.*?)\s*&\s*\\textbf\{\(d\)\}\s*(.*?)\s*\\\\",
        re.DOTALL
    )
    answer_pattern = re.compile(r"Correct Answer: \(([a-d])\)")

    sections = re.split(r"\\section\*\{Question (\d+)\}", raw)
    i = 1
    while i < len(sections) - 1:
        qnum = int(sections[i])
        body = sections[i + 1]

        qbox_match = re.search(r"\\questionbox\{%(.*?)^\}", body, re.DOTALL | re.MULTILINE)
        stem = ""
        opts = ["", "", "", ""]
        if qbox_match:
            qbox = qbox_match.group(1)
            tab_match = re.search(r"\\begin\{tabular\}", qbox)
            if tab_match:
                stem = qbox[:tab_match.start()].strip()
                stem = re.sub(r"\\vspace\{0\.5em\}\s*$", "", stem).strip()

            opt_matches = re.findall(
                r"\\textbf\{\(([a-d])\)\}\s*(.*?)(?=\s*(?:&|\\\\))", qbox, re.DOTALL
            )
            for letter, text in opt_matches:
                idx = "abcd".index(letter)
                opts[idx] = text.strip()

        ans_match = answer_pattern.search(body)
        answer_key = ans_match.group(1) if ans_match else "?"

        questions.append({
            "n": qnum,
            "stem_latex": stem,
            "opts": opts,
            "answer_key": answer_key,
        })
        i += 2

    return questions


def discover_question_nums(sol_dir: Path) -> list[int]:
    q_pat = re.compile(r"^q(\d{3})\.tex$", re.I)
    nums: list[int] = []
    for f in sol_dir.iterdir():
        if f.is_file():
            m = q_pat.match(f.name)
            if m:
                nums.append(int(m.group(1)))
    return sorted(nums)


def main() -> int:
    ap = argparse.ArgumentParser(description="Reformat q*.tex via OpenRouter or DeepSeek; rebuild PDF")
    ap.add_argument(
        "--sol-dir",
        type=Path,
        default=None,
        help="Folder containing selected_solutions.tex and qNNN.tex (default: bitsat/solution_gemini)",
    )
    ap.add_argument(
        "--subtitle",
        type=str,
        default=None,
        help="PDF title second line (plain text; use for model name). Default from provider.",
    )
    args = ap.parse_args()

    cfg = load_formatter_config()
    if not cfg:
        print("Set OPEN_ROUTER_API_KEY or DEEPSEEK_API_KEY in .env", file=sys.stderr)
        return 1

    project_root = Path(__file__).resolve().parent
    sol_dir = (args.sol_dir or (project_root / "bitsat" / "solution_gemini")).resolve()
    if not sol_dir.is_dir():
        print(f"Not a directory: {sol_dir}", file=sys.stderr)
        return 1

    question_nums = discover_question_nums(sol_dir)
    if not question_nums:
        question_nums = [39, 47, 86, 91, 134, 135]

    tex_files = {n: sol_dir / f"q{n:03d}.tex" for n in question_nums}
    for n, f in tex_files.items():
        if not f.is_file():
            print(f"Missing {f}", file=sys.stderr)
            return 1

    prov = cfg.get("provider", "?")
    print(
        f"Reformatting {len(question_nums)} solutions in {sol_dir} via {prov} ({cfg.get('model', '')})...",
        file=sys.stderr,
    )

    reformatted: dict[int, str] = {}

    def do_reformat(n: int) -> tuple[int, str]:
        body = read_solution_body(tex_files[n])
        result = reformat_with_deepseek(body, n, cfg)
        return n, result

    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = {ex.submit(do_reformat, n): n for n in question_nums}
        for fut in as_completed(futs):
            n = futs[fut]
            try:
                qn, result = fut.result()
                reformatted[qn] = result
                print(f"  OK Q{qn}", flush=True)
            except Exception as e:
                print(f"  ERR Q{n}: {e}", file=sys.stderr)
                reformatted[n] = read_solution_body(tex_files[n])

    master_tex = sol_dir / "selected_solutions.tex"
    questions = extract_question_data_from_master(master_tex)

    if not questions:
        print("Could not parse question data from existing tex. Aborting.", file=sys.stderr)
        return 1

    img_dir_rel = graphicspath_relative(sol_dir)
    out_tex = sol_dir / "selected_solutions.tex"
    sub = args.subtitle
    if not sub:
        sub = "OpenRouter (DeepSeek) layout" if prov == "openrouter" else "DeepSeek layout"
    build_master_tex(questions, reformatted, out_tex, img_dir_rel, subtitle=sub)
    print(f"Wrote {out_tex}", file=sys.stderr)

    # Save formatted fragments for manual diff
    model_tag = cfg.get("model", "formatter").replace("/", "-")
    for n in question_nums:
        body = reformatted.get(n)
        if body is None:
            continue
        hdr = f"% Question {n} — reformatted via {prov} ({cfg.get('model', '')})\n\n"
        (sol_dir / f"q{n:03d}.tex").write_text(hdr + body.strip() + "\n", encoding="utf-8")

    rc = run_pdflatex(sol_dir, out_tex.name)
    if rc != 0:
        return rc

    print(f"\nDone! PDF at: {sol_dir / 'selected_solutions.pdf'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
