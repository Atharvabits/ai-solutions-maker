#!/usr/bin/env python3
"""
Build PDFs from bitsat/bitsat.txt:

  Default: bitsat_all_questions_1_142.pdf — all 1–142 as (a)–(d) only (no solutions).

  --hybrid: solutions_hybrid_1_142.pdf — only questions with \\texttt{qNNN.tex} (Gemini);
  Problem + Solution; sections renumbered 1, 2, 3, … (original BITSAT index in a comment).

  python bitsat_all_questions_pdf.py
  python bitsat_all_questions_pdf.py --hybrid
  python bitsat_all_questions_pdf.py --no-pdf
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(Path(__file__).resolve().parent / ".env", override=False)


_load_dotenv()

from bitsat_gemini_train import ordered_image_paths, parse_blocks, project_root
from bitsat_latex_solutions import include_in_solutions_bundle, parse_question_only as parse_bitsat_stem


def _escape_pct(s: str) -> str:
    return re.sub(r"(?<!\\)%", r"\%", s)


def _esc_brackets(s: str) -> str:
    s = re.sub(r"\[option\s*(\d+)\]", r"{[}option \1{]}", s)
    s = re.sub(r"\[singlecorrect\]", r"{[}singlecorrect{]}", s)
    return s


def _latex_figs(qtext: str, paths: list[Path], *, width: str = "0.88\\linewidth") -> str:
    parts = qtext.split("[figure]")
    if len(parts) != len(paths) + 1:
        return _esc_brackets(_escape_pct(qtext.replace("[figure]", "[missing figure]")))
    out: list[str] = []
    for i, chunk in enumerate(parts):
        out.append(_esc_brackets(_escape_pct(chunk)))
        if i < len(paths):
            p = paths[i]
            rel = f"../images/{p.name}"
            out.append(
                f"\n\\begin{{center}}\n\\includegraphics[width={width}]{{{rel}}}\n\\end{{center}}\n"
            )
    return "".join(out)


def format_stem(stem_raw: str, bitsat_dir: Path) -> str:
    stem_raw = stem_raw.strip()
    if not stem_raw:
        return r"\textit{(no stem text in bitsat.txt)}"
    qtext, paths = ordered_image_paths(stem_raw, bitsat_dir)
    return _latex_figs(qtext, paths, width="0.88\\linewidth")


def format_option(opt: str, bitsat_dir: Path) -> str:
    opt = opt.strip()
    if not opt:
        return r"\textemdash"
    if "<img" in opt.lower():
        qtext, paths = ordered_image_paths(opt, bitsat_dir)
        if not paths:
            return _esc_brackets(_escape_pct(opt))
        return _latex_figs(qtext, paths, width="0.38\\linewidth")
    return _esc_brackets(_escape_pct(opt))


def parse_question_only(block: str, bitsat_dir: Path) -> dict[str, Any] | None:
    """Same as bitsat_latex_solutions: stem text with [figure] + image paths (no solution)."""
    if "[solution]" not in block:
        return None
    q_part = block.split("[solution]", 1)[0].strip()
    qm = re.search(r"Question\s*\[(\d+)\]", q_part)
    if not qm:
        return None
    qnum = int(qm.group(1))
    qtext, qpaths = ordered_image_paths(q_part, bitsat_dir)
    return {
        "question_num": qnum,
        "question_with_placeholders": qtext,
        "question_image_paths": qpaths,
    }


def parse_question_block(block: str, bitsat_dir: Path) -> dict[str, Any] | None:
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
        r"^Question\s*\[\d+\]\s*\[singlecorrect\]\s*\n?",
        "",
        stem_raw,
        flags=re.M,
    ).strip()
    opts: list[str] = []
    if matches:
        for i in range(len(matches)):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(q_part)
            opts.append(q_part[matches[i].end() : end].strip())
    while len(opts) < 4:
        opts.append("")
    opts = opts[:4]
    return {"n": n, "stem_raw": stem_raw, "options": opts}


def build_tex(blocks: list[str], bitsat_dir: Path, out_tex: Path) -> None:
    by_num: dict[int, dict[str, Any]] = {}
    for block in blocks:
        p = parse_question_block(block, bitsat_dir)
        if p:
            by_num[p["n"]] = p

    body: list[str] = []
    for n in range(1, 143):
        p = by_num.get(n)
        if not p:
            body.append(
                f"\\noindent\\textbf{{{n}.}}\\quad "
                f"\\textit{{(missing question block in bitsat.txt)}}\\par\\vspace{{1.2em}}\n\n"
            )
            continue
        stem_tex = format_stem(p["stem_raw"], bitsat_dir)
        oa, ob, oc, od = (format_option(p["options"][i], bitsat_dir) for i in range(4))
        body.append(
            f"\\noindent\\textbf{{{n}.}}\\quad\n"
            f"{stem_tex}\n\n"
            f"\\vspace{{0.5em}}\n"
            f"\\begin{{tabular}}{{@{{}}p{{0.47\\linewidth}}p{{0.47\\linewidth}}@{{}}}}\n"
            f"(a) {oa} & (b) {ob} \\\\\n"
            f"(c) {oc} & (d) {od} \\\\\n"
            f"\\end{{tabular}}\n"
            f"\\vspace{{1.2em}}\n\n"
        )

    doc = (
        "\\documentclass[11pt]{article}\n"
        "\\usepackage[margin=1in]{geometry}\n"
        "\\usepackage[utf8]{inputenc}\n"
        "\\usepackage[T1]{fontenc}\n"
        "\\usepackage{amsmath,amssymb,bm}\n"
        "\\usepackage{graphicx}\n"
        "\\graphicspath{{../images/}}\n"
        "\\setlength{\\parindent}{0pt}\n"
        "\\title{BITSAT --- Questions 1--142}\n"
        "\\author{Compiled from \\texttt{bitsat/bitsat.txt} (stems and options only). "
        "Options labelled (a)--(d).}\n"
        "\\date{}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        "\\thispagestyle{empty}\n"
        "\\newpage\n"
        "\\setcounter{page}{1}\n"
        + "".join(body)
        + "\\end{document}\n"
    )
    out_tex.write_text(doc, encoding="utf-8")


def build_hybrid_tex(
    blocks: list[str],
    bitsat_dir: Path,
    out_dir: Path,
    out_tex: Path,
) -> None:
    """
    Only questions that have Gemini solution file qNNN.tex. Problem + \\input{qNNN}.
    Section titles are serial: Question 1, 2, 3, … (original BITSAT index in a % comment).
    """
    blocks_by_num: dict[int, str] = {}
    for block in blocks:
        m = re.search(r"Question\s*\[(\d+)\]", block)
        if m:
            blocks_by_num[int(m.group(1))] = block

    orig_with_tex: list[int] = []
    for n in range(1, 143):
        qf = out_dir / f"q{n:03d}.tex"
        block = blocks_by_num.get(n)
        if not block:
            continue
        po = parse_bitsat_stem(block, bitsat_dir)
        if not po:
            continue
        if include_in_solutions_bundle(po, qf):
            orig_with_tex.append(n)

    body: list[str] = []
    for serial, orig_n in enumerate(orig_with_tex, start=1):
        block = blocks_by_num.get(orig_n)
        if not block:
            continue
        po = parse_bitsat_stem(block, bitsat_dir)
        if not po:
            continue
        prob = _latex_figs(
            po["question_with_placeholders"],
            po["question_image_paths"],
            width="0.88\\linewidth",
        )
        body.append(
            f"% Original BITSAT question {orig_n} (file q{orig_n:03d}.tex)\n"
            f"\\section{{Question {serial}}}\n"
            f"\\subsection*{{Problem}}\n"
            f"{prob.strip()}\n\n"
            f"\\subsection*{{Solution}}\n"
            f"\\input{{q{orig_n:03d}}}\n\n"
        )

    total = len(orig_with_tex)
    doc = (
        "\\documentclass[11pt]{article}\n"
        "\\usepackage[margin=1in]{geometry}\n"
        "\\usepackage[utf8]{inputenc}\n"
        "\\usepackage[T1]{fontenc}\n"
        "\\usepackage{amsmath,amssymb,bm}\n"
        "\\usepackage{graphicx}\n"
        "\\usepackage{tikz}\n"
        "\\graphicspath{{../images/}}\n"
        "\\DeclareUnicodeCharacter{2234}{\\ensuremath{\\therefore}}\n"
        "\\setlength{\\parindent}{0pt}\n"
        f"\\title{{BITSAT --- {total} questions with solutions (numbered 1--{total})}}\n"
        "\\author{Each item is Problem + Gemini solution (\\texttt{qNNN.tex}). "
        "Sections are serial; original BITSAT numbers are in \\texttt{\\%} comments.}\n"
        "\\date{}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        "\\tableofcontents\n"
        "\\newpage\n"
        + "".join(body)
        + "\\end{document}\n"
    )
    out_tex.write_text(doc, encoding="utf-8")


def run_pdflatex(out_dir: Path, tex_name: str) -> int:
    tex = out_dir / tex_name
    for _ in range(2):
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
            print(r.stdout[-5000:] if r.stdout else "", file=sys.stderr)
            print(r.stderr[-2000:] if r.stderr else "", file=sys.stderr)
            return r.returncode
    print(f"PDF: {out_dir / (tex.stem + '.pdf')}", file=sys.stderr)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="BITSAT all questions 1–142 PDF (a–d options)")
    ap.add_argument("--bitsat-dir", type=Path, default=project_root() / "bitsat")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Default: bitsat/solution_gemini",
    )
    ap.add_argument(
        "--hybrid",
        action="store_true",
        help="Build solutions_hybrid_1_142: only qNNN.tex with Gemini; serial Question 1..K",
    )
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args()

    bitsat_dir = args.bitsat_dir.resolve()
    out_dir = (args.out_dir or (bitsat_dir / "solution_gemini")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    txt = bitsat_dir / "bitsat.txt"
    if not txt.is_file():
        print(f"Missing {txt}", file=sys.stderr)
        return 1

    raw = txt.read_text(encoding="utf-8", errors="replace")
    blocks = parse_blocks(raw)

    if args.hybrid:
        out_tex = out_dir / "solutions_hybrid_1_142.tex"
        build_hybrid_tex(blocks, bitsat_dir, out_dir, out_tex)
        print(f"Wrote {out_tex}", file=sys.stderr)
        if not args.no_pdf:
            return run_pdflatex(out_dir, out_tex.name)
        return 0

    out_tex = out_dir / "bitsat_all_questions_1_142.tex"
    build_tex(blocks, bitsat_dir, out_tex)
    print(f"Wrote {out_tex}", file=sys.stderr)
    if not args.no_pdf:
        return run_pdflatex(out_dir, out_tex.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
