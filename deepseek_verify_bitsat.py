#!/usr/bin/env python3
"""
Verify Gemini-generated LaTeX solutions against bitsat.txt answer keys using DeepSeek API.

Reads official keys from bitsat.txt (never uses bundled solution text for verification).
For each qNNN.tex, asks DeepSeek whether the solution correctly supports the official option.

Environment:
  DEEPSEEK_API_KEY   required (https://api.deepseek.com OpenAI-compatible API)

Example:
  DEEPSEEK_API_KEY=sk-... python deepseek_verify_bitsat.py --out-dir bitsat/solution_gemini
  python deepseek_verify_bitsat.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(Path(__file__).resolve().parent / ".env", override=False)


_load_dotenv()

from openai import OpenAI

from bitsat_gemini_train import ANSWER_KEY, parse_blocks, project_root

GEMINI_ANSWER = re.compile(
    r"\\paragraph\{Answer:\}\s*\\textbf\{\((\d)\)\}",
    re.IGNORECASE | re.DOTALL,
)


def extract_gemini_choice(tex: str) -> int | None:
    m = GEMINI_ANSWER.search(tex)
    if m:
        n = int(m.group(1))
        return n if 1 <= n <= 4 else None
    m = re.search(r"\\boxed\{\\text\{(\d)\}\}", tex)
    if m:
        return int(m.group(1))
    m = re.findall(r"\\textbf\{\((\d)\)\}", tex)
    if m:
        return int(m[-1])
    return None


def parse_official_key(block: str) -> tuple[int | None, int | None]:
    """Return (question_num, correct 1-4) from a [START]..[END] block."""
    if "[solution]" not in block:
        return None, None
    q_part, sol_part = block.split("[solution]", 1)
    sol_part = sol_part.lstrip()
    ak = ANSWER_KEY.match(sol_part)
    if not ak:
        return None, None
    letter = ak.group(1).lower()
    correct = ord(letter) - ord("a") + 1
    qm = re.search(r"Question\s*\[(\d+)\]", q_part)
    qnum = int(qm.group(1)) if qm else None
    return qnum, correct


def build_official_map(bitsat_txt: Path) -> dict[int, int]:
    raw = bitsat_txt.read_text(encoding="utf-8", errors="replace")
    blocks = parse_blocks(raw)
    out: dict[int, int] = {}
    for b in blocks:
        qn, c = parse_official_key(b)
        if qn is not None and c is not None:
            out[qn] = c
    return out


def deepseek_verify(
    client: OpenAI,
    *,
    question_stem: str,
    official: int,
    solution_tex: str,
) -> dict[str, Any]:
    """Ask DeepSeek if the solution correctly matches the official answer."""
    stem = question_stem[:6000]
    sol = solution_tex[:12000]
    prompt = f"""You are checking a BITSAT multiple-choice problem.

Official answer key: option ({official}) — options are numbered (1)–(4).

Question stem (LaTeX/plain text):
---
{stem}
---

Student solution (LaTeX fragment):
---
{sol}
---

Task: Decide whether the student solution is correct for this question, i.e. whether its reasoning leads to the official option ({official}).

Respond with JSON only, no markdown:
{{"matches": true or false, "brief_reason": "one short sentence"}}"""

    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    raw = (resp.choices[0].message.content or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"matches": None, "brief_reason": raw, "parse_error": True}


def main() -> int:
    ap = argparse.ArgumentParser(description="DeepSeek verify BITSAT Gemini solutions")
    ap.add_argument("--bitsat-dir", type=Path, default=project_root() / "bitsat")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Folder with qNNN.tex (default: bitsat/solution_gemini)",
    )
    ap.add_argument("--limit", type=int, default=0, help="Max questions to call API (0=all)")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Only compare parsed \\textbf{{(N)}} vs official key; no DeepSeek calls",
    )
    ap.add_argument("--sleep", type=float, default=0.15, help="Seconds between API calls")
    args = ap.parse_args()

    bitsat_dir = args.bitsat_dir.resolve()
    out_dir = (args.out_dir or (bitsat_dir / "solution_gemini")).resolve()
    txt_path = bitsat_dir / "bitsat.txt"
    if not txt_path.is_file():
        print(f"Missing {txt_path}", file=sys.stderr)
        return 1

    official = build_official_map(txt_path)
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not args.dry_run and not api_key:
        print("Set DEEPSEEK_API_KEY or use --dry-run", file=sys.stderr)
        return 1

    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com") if api_key else None

    jsonl_path = out_dir / "deepseek_verify.jsonl"
    summary_path = out_dir / "deepseek_verify_summary.txt"
    jsonl_path.write_text("", encoding="utf-8")

    tex_files = sorted(
        out_dir.glob("q[0-9][0-9][0-9].tex"),
        key=lambda p: int(p.stem[1:]),
    )
    if args.limit:
        tex_files = tex_files[: args.limit]

    rows: list[dict[str, Any]] = []
    for tex_path in tex_files:
        n = int(tex_path.stem[1:])
        body = tex_path.read_text(encoding="utf-8", errors="replace")
        gemini_choice = extract_gemini_choice(body)
        key = official.get(n)
        deterministic = (
            None
            if key is None or gemini_choice is None
            else (gemini_choice == key)
        )

        rec: dict[str, Any] = {
            "question_num": n,
            "official_option": key,
            "parsed_gemini_option": gemini_choice,
            "deterministic_match": deterministic,
        }

        if args.dry_run:
            rec["deepseek_matches"] = None
            rec["deepseek_reason"] = None
            rows.append(rec)
            continue

        assert client is not None
        block_for_stem = None
        raw = txt_path.read_text(encoding="utf-8", errors="replace")
        for blk in parse_blocks(raw):
            if re.search(rf"Question\s*\[{n}\]", blk):
                block_for_stem = blk
                break
        if not block_for_stem or "[solution]" not in block_for_stem:
            stem = ""
        else:
            stem = block_for_stem.split("[solution]", 1)[0].strip()

        if key is None:
            rec["deepseek_matches"] = None
            rec["deepseek_reason"] = "no official key in bitsat.txt"
        elif gemini_choice is None:
            rec["deepseek_matches"] = None
            rec["deepseek_reason"] = "could not parse Answer line in q file"
        else:
            try:
                ds = deepseek_verify(
                    client,
                    question_stem=stem,
                    official=key,
                    solution_tex=body,
                )
                rec["deepseek_matches"] = ds.get("matches")
                rec["deepseek_reason"] = ds.get("brief_reason")
            except Exception as e:
                rec["deepseek_matches"] = None
                rec["deepseek_reason"] = repr(e)

        rows.append(rec)
        time.sleep(args.sleep)

        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tag = (
            "OK"
            if rec.get("deepseek_matches") is True
            else ("NO" if rec.get("deepseek_matches") is False else "--")
        )
        print(f"Q{n:03d} deterministic={deterministic} deepseek={tag}")

    # Summary file
    lines = [
        "BITSAT solution verification (DeepSeek)\n",
        "=" * 60 + "\n",
    ]
    for r in rows:
        n = r["question_num"]
        det = r.get("deterministic_match")
        ds = r.get("deepseek_matches")
        lines.append(
            f"Q{n:03d}  official={r.get('official_option')}  "
            f"gemini_stated={r.get('parsed_gemini_option')}  "
            f"key_match={det}  deepseek_ok={ds}\n"
        )
    summary_path.write_text("".join(lines), encoding="utf-8")
    print(f"Wrote {summary_path}", file=sys.stderr)
    print(f"Wrote {jsonl_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
