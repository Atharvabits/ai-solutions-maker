#!/usr/bin/env python3
"""
Compare Gemini-stated answers in qNNN.tex with official keys in bitsat/bitsat.txt.

Uses the same question set and order as solutions_all.pdf (include_in_solutions_bundle).

  python verify_bitsat_solutions_keys.py
  python verify_bitsat_solutions_keys.py --bitsat-dir bitsat --out-dir bitsat/solution_gemini
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from bitsat_gemini_train import parse_blocks, project_root

from bitsat_latex_solutions import (
    answer_letter_from_q_tex_file,
    blocks_by_question_num,
    list_included_questions_in_order,
    max_question_in_blocks,
)


def official_letter_from_block(block: str) -> str | None:
    m = re.search(r"answerkey\s*-\s*\(([a-d])\)", block, re.I)
    return m.group(1).lower() if m else None


def gemini_letter_or_none(qf: Path) -> str | None:
    """Parse Gemini-stated choice: \\paragraph{Answer:}, then \\boxed{...}, then last \\textbf{(n)}."""
    letter = answer_letter_from_q_tex_file(qf)
    if letter != "?":
        return letter
    try:
        tex = qf.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    body_lines = [ln for ln in tex.splitlines() if not ln.strip().startswith("%")]
    body = "\n".join(body_lines)
    m = re.search(r"\\boxed\{\\text\{(\d)\}\}", body)
    if m:
        i = int(m.group(1))
        if 1 <= i <= 4:
            return "abcd"[i - 1]
    m = re.search(r"\\boxed\{\\text\{\((\d)\)\}\}", body)
    if m:
        i = int(m.group(1))
        if 1 <= i <= 4:
            return "abcd"[i - 1]
    found = re.findall(r"\\textbf\{\((\d)\)\}", body)
    if found:
        i = int(found[-1])
        if 1 <= i <= 4:
            return "abcd"[i - 1]
    return None


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Verify qNNN.tex answers vs bitsat.txt answer keys (solutions_all set)"
    )
    ap.add_argument("--bitsat-dir", type=Path, default=project_root() / "bitsat")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Folder with qNNN.tex (default: bitsat/solution_gemini)",
    )
    ap.add_argument(
        "--write-report",
        action="store_true",
        help="Write verify_answer_keys_report.txt next to the PDFs",
    )
    args = ap.parse_args()

    bitsat_dir = args.bitsat_dir.resolve()
    out_dir = (args.out_dir or (bitsat_dir / "solution_gemini")).resolve()
    txt_path = bitsat_dir / "bitsat.txt"
    if not txt_path.is_file():
        print(f"Missing {txt_path}", file=sys.stderr)
        return 1

    raw = txt_path.read_text(encoding="utf-8", errors="replace")
    blocks = parse_blocks(raw)
    q_hi = max_question_in_blocks(blocks, bitsat_dir)
    included = list_included_questions_in_order(blocks, bitsat_dir, out_dir, 1, q_hi)
    by_num = blocks_by_question_num(blocks)

    match: list[tuple[int, str]] = []
    mismatch: list[tuple[int, str, str]] = []
    no_official: list[int] = []
    no_gemini: list[int] = []

    for parsed in included:
        n = parsed["question_num"]
        block = by_num.get(n, "")
        off = official_letter_from_block(block)
        qf = out_dir / f"q{n:03d}.tex"
        gem = gemini_letter_or_none(qf)

        if gem is None:
            no_gemini.append(n)
            continue
        if off is None:
            no_official.append(n)
            continue
        if off == gem:
            match.append((n, off))
        else:
            mismatch.append((n, off, gem))

    lines: list[str] = []
    lines.append("BITSAT — verify Gemini \\paragraph{Answer} vs bitsat answerkey\n")
    lines.append(f"(same {len(included)} questions as solutions_all.pdf)\n")
    lines.append("=" * 72 + "\n")
    lines.append(
        f"Match (official key present and equals Gemini):     {len(match)}\n"
        f"Mismatch:                                            {len(mismatch)}\n"
        f"No official key in bitsat (answerkey empty):        {len(no_official)}\n"
        f"Could not parse Gemini answer in qNNN.tex:           {len(no_gemini)}\n"
    )
    lines.append("=" * 72 + "\n")

    if mismatch:
        lines.append("\nMismatches (bitsat key vs Gemini-stated):\n")
        for n, off, gem in mismatch:
            lines.append(f"  Q{n:03d}  official=({off})  Gemini=({gem})\n")

    if no_official:
        lines.append(
            f"\nNo official letter in bitsat.txt (skipped compare): "
            f"{', '.join(f'Q{n}' for n in no_official)}\n"
        )

    if no_gemini:
        lines.append(
            f"\nCould not parse Answer in q.tex: "
            f"{', '.join(f'Q{n}' for n in no_gemini)}\n"
        )

    report = "".join(lines)
    print(report, end="")

    if args.write_report:
        p = out_dir / "verify_answer_keys_report.txt"
        p.write_text(report, encoding="utf-8")
        print(f"Wrote {p}", file=sys.stderr)

    return 1 if mismatch else 0


if __name__ == "__main__":
    raise SystemExit(main())
