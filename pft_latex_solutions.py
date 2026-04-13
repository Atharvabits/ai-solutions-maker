#!/usr/bin/env python3
"""
PFT test (e.g. test-01-pft): Gemini LaTeX solutions from question stem images only.
Does not load official solution images or **[correct]** from markdown.

Environment: GEMINI_API_KEY, GEMINI_MODEL
"""

from __future__ import annotations

import argparse
import json
import os
import re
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

from google import genai
from google.genai import types

from bitsat_gemini_train import (
    DEFAULT_MODEL,
    generate_with_retry,
    mime_for,
    project_root,
    text_from_gemini_response,
)
from gemini_pft_train import IMAGE_REF, resolve_image

PROMPT_LATEX = """You are solving a BITSAT PFT multiple-choice question.
The images above show the question stem (read all stem images in order). Options may appear in the images.

Solve step by step on your own.

Output requirements:
- Return ONLY a LaTeX fragment (no preamble, no \\documentclass). The document already loads amsmath, amssymb, geometry.
- Use align*, gather*, or aligned for multi-line math where helpful.
- End with: \\paragraph{Answer:} \\textbf{(N)} where N is 1, 2, 3, or 4.
- No markdown fences. No text outside LaTeX."""


def stem_paths_from_md(md_path: Path) -> tuple[list[Path], list[str]]:
    text = md_path.read_text(encoding="utf-8")
    before = text.split("### Options", 1)[0] if "### Options" in text else text
    if "### Stem" not in before:
        return [], ["no ### Stem"]
    stem_block = before.split("### Stem", 1)[1]
    refs = IMAGE_REF.findall(stem_block)
    paths: list[Path] = []
    missing: list[str] = []
    for r in refs:
        p = resolve_image(md_path, r)
        if p is None:
            missing.append(r)
        else:
            paths.append(p)
    return paths, missing


def question_index(md_path: Path) -> int:
    m = re.search(r"q(\d+)", md_path.stem, re.I)
    return int(m.group(1)) if m else -1


def run_latex_for_stem(
    client: genai.Client,
    model: str,
    stem_paths: list[Path],
) -> str:
    parts: list[types.Part] = []
    for p in stem_paths:
        parts.append(
            types.Part.from_bytes(data=p.read_bytes(), mime_type=mime_for(p))
        )
    parts.append(types.Part.from_text(text=PROMPT_LATEX))
    config = types.GenerateContentConfig(temperature=0.2)
    resp = generate_with_retry(client, model, parts, config)
    return text_from_gemini_response(resp)


def main() -> int:
    ap = argparse.ArgumentParser(description="Gemini LaTeX solutions for PFT questions (stem images only)")
    ap.add_argument(
        "--questions-dir",
        type=Path,
        default=project_root() / "pft-full-tests" / "test-01-pft" / "questions",
    )
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=5)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Default: <test-01-pft>/solution_gemini",
    )
    args = ap.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Set GEMINI_API_KEY", file=sys.stderr)
        return 1

    qdir = args.questions_dir.resolve()
    test_root = qdir.parent
    out_dir = (args.out_dir or (test_root / "solution_gemini")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    md_files = sorted(
        qdir.glob("q*.md"),
        key=lambda p: int(re.search(r"q(\d+)", p.stem, re.I).group(1)),
    )

    model = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
    client = genai.Client(api_key=api_key)

    jsonl_path = out_dir / "gemini_latex.jsonl"
    if jsonl_path.exists():
        jsonl_path.unlink()

    for md in md_files:
        n = question_index(md)
        if n < args.start or n > args.end:
            continue

        stem_paths, missing = stem_paths_from_md(md)
        rec: dict[str, Any] = {
            "question": md.name,
            "index": n,
            "model": model,
            "status": "pending",
        }
        if not stem_paths:
            rec["status"] = "skip"
            rec["missing"] = missing
            print(f"SKIP {md.name} missing stem images: {missing}", file=sys.stderr)
            with jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            continue

        try:
            body = run_latex_for_stem(client, model, stem_paths)
            rec["status"] = "ok"
            rec["latex"] = body
            out_tex = out_dir / f"q{n:03d}.tex"
            out_tex.write_text(
                f"% PFT test-01-pft Question {n} — Gemini LaTeX (stem images only; no official solution)\n"
                f"% Stem images: {len(stem_paths)}\n\n"
                + body
                + "\n",
                encoding="utf-8",
            )
            print(f"OK {md.name} -> {out_tex.name}")
        except Exception as e:
            rec["status"] = "error"
            rec["error"] = repr(e)
            print(f"ERR {md.name} {e!r}", file=sys.stderr)

        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Master file for this range
    master = out_dir / f"solutions_q{args.start:03d}_q{args.end:03d}.tex"
    inputs = []
    for i in range(args.start, args.end + 1):
        if (out_dir / f"q{i:03d}.tex").is_file():
            inputs.append(f"\\section{{Question {i}}}\n\\input{{q{i:03d}}}\n")
    title = f"PFT Test 1 — LaTeX solutions (questions {args.start}–{args.end})"
    master.write_text(
        "\\documentclass[11pt]{article}\n"
        "\\usepackage[margin=1in]{geometry}\n"
        "\\usepackage{amsmath,amssymb}\n"
        "\\usepackage{graphicx}\n"
        f"\\title{{{title}}}\n"
        "\\date{}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        + "".join(inputs)
        + "\\end{document}\n",
        encoding="utf-8",
    )
    print(f"Wrote {master}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
