#!/usr/bin/env python3
"""
BITSAT bundle (bitsat/bitsat.txt + bitsat/images/): parse questions, options,
answer key, and embedded figures; call Gemini.

  exam   — question text + in-question images only → JSON choice vs answerkey
  digest — question + solution text and images → revision JSON (corpus, not API
           fine-tuning)

Environment: GEMINI_API_KEY (required), GEMINI_MODEL (optional).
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

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-pro")

IMG_TAG = re.compile(r"<img\s+src=[\"']([^\"']+)[\"']", re.I)
ANSWER_KEY = re.compile(r"answerkey\s*-\s*\(([a-d])\)", re.I)

PROMPT_EXAM = """You are solving a BITSAT-style multiple-choice question.
The message has question text (LaTeX math is in \\( \\) or \\[ \\]) and may include
[figure] placeholders; any images attached after the text appear in order for each placeholder.
Choose exactly one option: 1, 2, 3, or 4 matching options (1)-(4).
Respond with JSON only: {"choice": <integer 1-4>}."""

PROMPT_DIGEST = """You are given a BITSAT question (with figures) and its worked solution (with figures).
The correct option index is {correct} (1=a … 4=d).
Produce a concise revision note from the solution.
Respond with JSON only."""


def project_root() -> Path:
    return Path(__file__).resolve().parent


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


def resolve_bitsat_image(ref: str, bitsat_dir: Path) -> Path | None:
    ref = ref.strip().replace("\\", "/")
    candidates = [
        bitsat_dir / ref,
        bitsat_dir / "images" / ref,
        bitsat_dir / "images" / Path(ref).name,
    ]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    return None


def ordered_image_paths(segment: str, bitsat_dir: Path) -> tuple[str, list[Path]]:
    """Return text with [figure] placeholders and list of resolved image paths in order."""
    paths: list[Path] = []
    out: list[str] = []
    pos = 0
    for m in IMG_TAG.finditer(segment):
        if m.start() > pos:
            out.append(segment[pos : m.start()])
        p = resolve_bitsat_image(m.group(1), bitsat_dir)
        if p is not None:
            paths.append(p)
        out.append("[figure]")
        pos = m.end()
    if pos < len(segment):
        out.append(segment[pos:])
    return "".join(out).strip(), paths


def build_multimodal_parts(
    intro: str,
    question_segment: str,
    bitsat_dir: Path,
    extra_tail: str = "",
) -> list[types.Part]:
    """One text block (intro + question with placeholders) then question images in order."""
    qtext, imgs = ordered_image_paths(question_segment, bitsat_dir)
    parts: list[types.Part] = [
        types.Part.from_text(text=intro + "\n\n" + qtext + extra_tail)
    ]
    for p in imgs:
        parts.append(
            types.Part.from_bytes(data=p.read_bytes(), mime_type=mime_for(p))
        )
    return parts


def parse_blocks(raw: str) -> list[str]:
    blocks: list[str] = []
    for m in re.finditer(r"\[START\](.*?)\[END\]", raw, re.DOTALL):
        blocks.append(m.group(1).strip())
    return blocks


def parse_question_block(block: str, bitsat_dir: Path) -> dict[str, Any] | None:
    if "[solution]" not in block:
        return None
    q_part, sol_part = block.split("[solution]", 1)
    sol_part = sol_part.lstrip()
    ak = ANSWER_KEY.match(sol_part)
    if not ak:
        return None
    letter = ak.group(1).lower()
    correct = ord(letter) - ord("a") + 1
    sol_body = sol_part[ak.end() :].strip()

    qm = re.search(r"Question\s*\[(\d+)\]", q_part)
    qnum = int(qm.group(1)) if qm else -1

    _, q_imgs = ordered_image_paths(q_part, bitsat_dir)
    sol_text, sol_imgs = ordered_image_paths(sol_body, bitsat_dir)

    return {
        "question_num": qnum,
        "question_raw": q_part.strip(),
        "solution_text": sol_text,
        "correct": correct,
        "question_image_paths": q_imgs,
        "solution_image_paths": sol_imgs,
        "missing_question_images": _missing_refs(q_part, bitsat_dir),
        "missing_solution_images": _missing_refs(sol_body, bitsat_dir),
    }


def text_from_gemini_response(resp: Any) -> str:
    """Concatenate only text parts from generate_content; avoids UserWarning when parts include thought_signature."""
    try:
        cands = getattr(resp, "candidates", None) or []
        if not cands:
            return (getattr(resp, "text", None) or "").strip()
        content = getattr(cands[0], "content", None)
        parts = getattr(content, "parts", None) if content else None
        if not parts:
            return (getattr(resp, "text", None) or "").strip()
        chunks: list[str] = []
        for p in parts:
            t = getattr(p, "text", None)
            if t:
                chunks.append(t)
        if chunks:
            return "".join(chunks).strip()
    except (AttributeError, IndexError, TypeError):
        pass
    return (getattr(resp, "text", None) or "").strip()


def _missing_refs(segment: str, bitsat_dir: Path) -> list[str]:
    bad: list[str] = []
    for m in IMG_TAG.finditer(segment):
        if resolve_bitsat_image(m.group(1), bitsat_dir) is None:
            bad.append(m.group(1))
    return bad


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


def generate_with_retry(
    client: genai.Client,
    model: str,
    parts: list[types.Part],
    config: types.GenerateContentConfig,
    *,
    max_retries: int = 5,
) -> Any:
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            return client.models.generate_content(
                model=model,
                contents=parts,
                config=config,
            )
        except genai_errors.ServerError as e:
            last_err = e
            msg = str(e).lower()
            if "503" in msg or "429" in msg or "unavailable" in msg:
                time.sleep(min(2**attempt, 30))
                continue
            raise
    assert last_err is not None
    raise last_err


def run_exam(
    client: genai.Client,
    model: str,
    parsed: dict[str, Any],
    bitsat_dir: Path,
) -> tuple[int | None, str]:
    parts = build_multimodal_parts(PROMPT_EXAM, parsed["question_raw"], bitsat_dir)
    config = types.GenerateContentConfig(
        temperature=0,
        response_mime_type="application/json",
        response_json_schema={
            "type": "object",
            "properties": {
                "choice": {"type": "integer", "minimum": 1, "maximum": 4}
            },
            "required": ["choice"],
        },
    )
    resp = generate_with_retry(client, model, parts, config)
    return _parse_choice_from_response(resp)


def run_digest(
    client: genai.Client,
    model: str,
    parsed: dict[str, Any],
    bitsat_dir: Path,
) -> tuple[dict[str, Any] | None, str]:
    qtext, qpaths = ordered_image_paths(parsed["question_raw"], bitsat_dir)
    stext = parsed["solution_text"]
    spaths = parsed["solution_image_paths"]
    head = PROMPT_DIGEST.format(correct=parsed["correct"])
    parts: list[types.Part] = [
        types.Part.from_text(
            text=head
            + "\n\n--- Question (text; [figure] order matches following images) ---\n"
            + qtext
        )
    ]
    for p in qpaths:
        parts.append(
            types.Part.from_bytes(data=p.read_bytes(), mime_type=mime_for(p))
        )
    parts.append(
        types.Part.from_text(
            text="\n--- Solution (text; [figure] order matches following images) ---\n"
            + stext
        )
    )
    for p in spaths:
        parts.append(
            types.Part.from_bytes(data=p.read_bytes(), mime_type=mime_for(p))
        )
    config = types.GenerateContentConfig(
        temperature=0.2,
        response_mime_type="application/json",
        response_json_schema={
            "type": "object",
            "properties": {
                "choice": {"type": "integer", "minimum": 1, "maximum": 4},
                "summary": {"type": "string"},
                "key_concepts": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["choice", "summary"],
        },
    )
    resp = generate_with_retry(client, model, parts, config)
    raw = text_from_gemini_response(resp)
    if resp.parsed is not None and isinstance(resp.parsed, dict):
        return resp.parsed, raw
    try:
        return json.loads(raw), raw
    except json.JSONDecodeError:
        return None, raw


def main() -> int:
    ap = argparse.ArgumentParser(description="Gemini on bitsat/ question bank")
    ap.add_argument(
        "--bitsat-dir",
        type=Path,
        default=project_root() / "bitsat",
        help="Folder containing bitsat.txt and images/",
    )
    ap.add_argument(
        "--mode",
        choices=("exam", "digest"),
        default="exam",
        help="exam: predict from question+figures; digest: Q+sol corpus",
    )
    ap.add_argument("--limit", type=int, default=0, help="Max questions (0=all)")
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="JSONL output (default: bitsat/gemini_exam.jsonl or digest.jsonl)",
    )
    ap.add_argument("--overwrite-out", action="store_true")
    args = ap.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Set GEMINI_API_KEY", file=sys.stderr)
        return 1

    bitsat_dir = args.bitsat_dir.resolve()
    txt_path = bitsat_dir / "bitsat.txt"
    if not txt_path.is_file():
        print(f"Missing {txt_path}", file=sys.stderr)
        return 1

    out = args.out or (
        bitsat_dir / ("gemini_digest.jsonl" if args.mode == "digest" else "gemini_exam.jsonl")
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite_out and out.exists():
        out.write_text("", encoding="utf-8")

    model = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
    client = genai.Client(api_key=api_key)

    raw = txt_path.read_text(encoding="utf-8", errors="replace")
    blocks = parse_blocks(raw)
    if args.limit:
        blocks = blocks[: args.limit]

    ok = bad = skipped = 0

    for block in blocks:
        parsed = parse_question_block(block, bitsat_dir)
        rec: dict[str, Any] = {"mode": args.mode}
        if not parsed:
            rec["status"] = "parse_skip"
            skipped += 1
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            continue

        rec["question_num"] = parsed["question_num"]
        rec["correct"] = parsed["correct"]

        if parsed["missing_question_images"]:
            rec["status"] = "skip"
            rec["reason"] = "missing_question_image"
            rec["missing"] = parsed["missing_question_images"]
            skipped += 1
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            continue

        if args.mode == "digest" and not parsed["solution_text"].strip():
            rec["status"] = "skip"
            rec["reason"] = "empty_solution"
            skipped += 1
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            continue

        try:
            if args.mode == "exam":
                pred, raw_resp = run_exam(client, model, parsed, bitsat_dir)
                rec["predicted"] = pred
                rec["raw_response"] = raw_resp[:2000]
                rec["match"] = pred == parsed["correct"]
                rec["status"] = "ok"
                if rec["match"]:
                    ok += 1
                else:
                    bad += 1
                tag = "OK" if rec["match"] else "XX"
                print(
                    f"{tag} Q{parsed['question_num']} correct={parsed['correct']} pred={pred}"
                )
            else:
                digest, raw_resp = run_digest(client, model, parsed, bitsat_dir)
                rec["digest"] = digest
                rec["raw_response"] = raw_resp[:4000]
                rec["status"] = "ok"
                ok += 1
                print(f"OK Q{parsed['question_num']} digest")
        except Exception as e:
            rec["status"] = "error"
            rec["error"] = repr(e)
            skipped += 1
            print(f"ERR Q{parsed['question_num']} {e!r}", file=sys.stderr)

        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if args.mode == "exam":
        n = ok + bad
        acc = ok / n if n else 0.0
        print(
            f"Done exam: match={ok} mismatch={bad} skipped={skipped} acc={acc:.4f}",
            file=sys.stderr,
        )
    else:
        print(f"Done digest: ok={ok} skipped={skipped}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
