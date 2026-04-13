#!/usr/bin/env python3
"""
PFT Test 1 (pft-full-tests/test-01-pft): read question stems and solutions from
markdown, resolve images (including test-01-pft/images/ and _s3-mirror/), and:

  * exam   — stem images only → MCQ prediction vs **(correct)** (fair test)
  * digest — stem + solution images → JSON summary for a review corpus (not
             API fine-tuning; Gemini has no custom training on your image folder)

Environment:
  GEMINI_API_KEY   required
  GEMINI_MODEL     optional, default gemini-2.5-pro

Optional project-root .env is loaded automatically (python-dotenv).
"""

from __future__ import annotations

import argparse
import json
import mimetypes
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

from google.genai import errors as genai_errors

from google import genai
from google.genai import types

from bitsat_gemini_train import text_from_gemini_response

IMAGE_REF = re.compile(r"!\[image\]\(([^)]+)\)")
CORRECT_OPTION = re.compile(
    r"^\s*(\d+)\.\s[^\n]*\*\*\(correct\)\*\*",
    re.MULTILINE,
)

DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-pro")

PROMPT_EXAM = """You are solving a BITSAT-style multiple-choice question.
The images above show the question stem (read all stem images in order).
Choose exactly one option: 1, 2, 3, or 4.
Respond with JSON only, no other text."""

PROMPT_DIGEST = """You are given (1) question stem image(s) first, then (2) official solution image(s).
The correct option index from the answer key is {correct} (1–4).
Read the solution figures and produce a concise revision note.
Respond with JSON only, no other text."""


def project_root() -> Path:
    return Path(__file__).resolve().parent


def resolve_image(md_path: Path, ref: str) -> Path | None:
    ref = ref.strip()
    if ref.startswith("http://") or ref.startswith("https://"):
        return None
    qdir = md_path.parent
    pft_tests = qdir.parent.parent

    candidates = [
        (qdir / ref).resolve(),
        (pft_tests / ref).resolve(),
    ]
    if re.match(r"^test-\d+-pft/", ref):
        candidates.append((pft_tests / ref).resolve())
    for p in candidates:
        if p.is_file():
            return p
    return None


def _refs_to_paths(md_path: Path, refs: list[str]) -> tuple[list[Path], list[str]]:
    paths: list[Path] = []
    missing: list[str] = []
    for r in refs:
        p = resolve_image(md_path, r)
        if p is None:
            missing.append(r)
        else:
            paths.append(p)
    return paths, missing


def parse_question(md_path: Path) -> dict[str, Any] | None:
    text = md_path.read_text(encoding="utf-8")
    if "### Options" not in text:
        return None
    head, rest = text.split("### Options", 1)
    stem_refs = IMAGE_REF.findall(head)
    m = CORRECT_OPTION.search(rest)
    if not m:
        return None
    correct = int(m.group(1))
    stem_paths, missing_stem = _refs_to_paths(md_path, stem_refs)

    solution_refs: list[str] = []
    for marker in ("### Solution / explanation", "### Solution"):
        if marker in text:
            sol_block = text.split(marker, 1)[1]
            solution_refs = IMAGE_REF.findall(sol_block)
            break

    solution_paths, missing_solution = _refs_to_paths(md_path, solution_refs)

    return {
        "stem_paths": stem_paths,
        "missing_stem_refs": missing_stem,
        "solution_paths": solution_paths,
        "missing_solution_refs": missing_solution,
        "correct": correct,
        "file": str(md_path),
    }


def mime_for(path: Path) -> str:
    mt, _ = mimetypes.guess_type(path.name)
    if mt:
        return mt
    suf = path.suffix.lower()
    if suf == ".png":
        return "image/png"
    if suf in (".jpg", ".jpeg"):
        return "image/jpeg"
    if suf == ".webp":
        return "image/webp"
    return "application/octet-stream"


def _parse_choice_from_response(resp: Any) -> tuple[int | None, str]:
    raw = text_from_gemini_response(resp)
    if resp.parsed is not None:
        if isinstance(resp.parsed, dict) and "choice" in resp.parsed:
            c = resp.parsed["choice"]
            if isinstance(c, int) and 1 <= c <= 4:
                return c, raw
    try:
        data = json.loads(raw)
        c = int(data["choice"])
        if 1 <= c <= 4:
            return c, raw
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        pass
    return None, raw


def ask_gemini(
    client: genai.Client,
    model: str,
    stem_paths: list[Path],
    *,
    max_retries: int = 5,
) -> tuple[int | None, str]:
    parts: list[types.Part] = []
    for p in stem_paths:
        parts.append(
            types.Part.from_bytes(data=p.read_bytes(), mime_type=mime_for(p))
        )
    parts.append(types.Part.from_text(text=PROMPT_EXAM))
    config = types.GenerateContentConfig(
        temperature=0,
        response_mime_type="application/json",
        response_json_schema={
            "type": "object",
            "properties": {
                "choice": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 4,
                    "description": "Selected option number",
                }
            },
            "required": ["choice"],
        },
    )
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=parts,
                config=config,
            )
            choice, raw = _parse_choice_from_response(resp)
            return choice, raw
        except genai_errors.ServerError as e:
            last_err = e
            msg = str(e).lower()
            if "503" in msg or "429" in msg or "unavailable" in msg:
                time.sleep(min(2**attempt, 30))
                continue
            raise
    assert last_err is not None
    raise last_err


def ask_gemini_digest(
    client: genai.Client,
    model: str,
    stem_paths: list[Path],
    solution_paths: list[Path],
    correct: int,
    *,
    max_retries: int = 5,
) -> tuple[dict[str, Any] | None, str]:
    parts: list[types.Part] = []
    for p in stem_paths:
        parts.append(
            types.Part.from_bytes(data=p.read_bytes(), mime_type=mime_for(p))
        )
    for p in solution_paths:
        parts.append(
            types.Part.from_bytes(data=p.read_bytes(), mime_type=mime_for(p))
        )
    parts.append(types.Part.from_text(text=PROMPT_DIGEST.format(correct=correct)))
    config = types.GenerateContentConfig(
        temperature=0.2,
        response_mime_type="application/json",
        response_json_schema={
            "type": "object",
            "properties": {
                "choice": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 4,
                    "description": "Must match the given correct option",
                },
                "summary": {
                    "type": "string",
                    "description": "2–5 sentence revision summary from the solution",
                },
                "key_concepts": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Short tags or formula names",
                },
            },
            "required": ["choice", "summary"],
        },
    )
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=parts,
                config=config,
            )
            raw = text_from_gemini_response(resp)
            if resp.parsed is not None and isinstance(resp.parsed, dict):
                return resp.parsed, raw
            data = json.loads(raw)
            if isinstance(data, dict):
                return data, raw
            return None, raw
        except genai_errors.ServerError as e:
            last_err = e
            msg = str(e).lower()
            if "503" in msg or "429" in msg or "unavailable" in msg:
                time.sleep(min(2**attempt, 30))
                continue
            raise
    assert last_err is not None
    raise last_err


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Gemini on PFT Test 1: exam (stem only) or digest (stem+solution corpus)"
    )
    ap.add_argument(
        "--test-dir",
        type=Path,
        default=project_root() / "pft-full-tests" / "test-01-pft" / "questions",
        help="Directory with q001.md …",
    )
    ap.add_argument("--limit", type=int, default=0, help="Max questions (0=all)")
    ap.add_argument(
        "--out",
        type=Path,
        default=project_root() / "pft-full-tests" / "gemini_test01_eval.jsonl",
        help="Append one JSON object per question",
    )
    ap.add_argument(
        "--overwrite-out",
        action="store_true",
        help="Truncate --out before running (default appends)",
    )
    ap.add_argument(
        "--mode",
        choices=("exam", "digest"),
        default="exam",
        help="exam: predict from stem only; digest: stem+solution → revision JSON corpus",
    )
    args = ap.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Set GEMINI_API_KEY", file=sys.stderr)
        return 1

    model = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
    client = genai.Client(api_key=api_key)

    md_files = sorted(
        args.test_dir.glob("q*.md"),
        key=lambda p: int(re.search(r"q(\d+)", p.stem, re.I).group(1)),
    )
    if args.limit:
        md_files = md_files[: args.limit]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite_out and args.out.exists():
        args.out.write_text("", encoding="utf-8")

    ok = 0
    bad = 0
    skipped = 0

    for md in md_files:
        rec: dict[str, Any] = {
            "question_file": md.name,
            "mode": args.mode,
        }
        parsed = parse_question(md)
        if not parsed or not parsed["stem_paths"]:
            rec["status"] = "skip"
            rec["reason"] = (
                "missing_stem"
                if parsed and parsed.get("missing_stem_refs")
                else "parse_fail"
            )
            if parsed:
                rec["missing_stem_refs"] = parsed.get("missing_stem_refs")
            skipped += 1
            with args.out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            continue

        rec["correct"] = parsed["correct"]
        rec["stem_image_count"] = len(parsed["stem_paths"])
        rec["solution_image_count"] = len(parsed.get("solution_paths") or [])

        if args.mode == "digest":
            if not parsed.get("solution_paths"):
                rec["status"] = "skip"
                rec["reason"] = "missing_solution"
                rec["missing_solution_refs"] = parsed.get("missing_solution_refs")
                skipped += 1
                with args.out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue
            try:
                digest, raw = ask_gemini_digest(
                    client,
                    model,
                    parsed["stem_paths"],
                    parsed["solution_paths"],
                    parsed["correct"],
                )
            except Exception as e:
                rec["status"] = "error"
                rec["error"] = repr(e)
                skipped += 1
                with args.out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue
            rec["digest"] = digest
            rec["raw_response"] = raw[:4000]
            rec["status"] = "ok"
            ok += 1
            with args.out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"OK {md.name} digest choice={digest.get('choice') if digest else None}")
            continue

        try:
            pred, raw = ask_gemini(client, model, parsed["stem_paths"])
        except Exception as e:
            rec["status"] = "error"
            rec["error"] = repr(e)
            skipped += 1
            with args.out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            continue

        rec["predicted"] = pred
        rec["raw_response"] = raw[:2000]
        match = pred == parsed["correct"]
        rec["match"] = match
        rec["status"] = "ok"
        if match:
            ok += 1
        else:
            bad += 1

        with args.out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tag = "OK" if match else "XX"
        print(f"{tag} {md.name} correct={parsed['correct']} pred={pred}")

    n = ok + bad
    if args.mode == "exam":
        acc = (ok / (ok + bad)) if (ok + bad) else 0.0
        print(
            f"Done: match={ok} mismatch={bad} skipped={skipped} "
            f"accuracy={acc:.4f} (on attempted)",
            file=sys.stderr,
        )
    else:
        print(
            f"Done: digest_ok={ok} skipped={skipped}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
