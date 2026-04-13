"""
OpenAI-compatible API for LaTeX solution formatting.

Priority:
  1. OPEN_ROUTER_API_KEY + https://openrouter.ai/api/v1 (model: OPEN_ROUTER_MODEL or deepseek/deepseek-chat-v3-0324)
  2. DEEPSEEK_API_KEY + https://api.deepseek.com (model: deepseek-chat)
"""

from __future__ import annotations

import os
from typing import Any


def _strip_key(s: str | None) -> str:
    if not s:
        return ""
    return s.strip().strip('"').strip("'")


def load_formatter_config() -> dict[str, Any] | None:
    or_key = _strip_key(os.environ.get("OPEN_ROUTER_API_KEY"))
    if or_key:
        model = _strip_key(os.environ.get("OPEN_ROUTER_MODEL"))
        if not model:
            model = "deepseek/deepseek-v3.2"
        return {
            "api_key": or_key,
            "base_url": "https://openrouter.ai/api/v1",
            "model": model,
            "provider": "openrouter",
        }
    ds_key = _strip_key(os.environ.get("DEEPSEEK_API_KEY"))
    if ds_key:
        m = _strip_key(os.environ.get("DEEPSEEK_FORMAT_MODEL")) or "deepseek-chat"
        return {
            "api_key": ds_key,
            "base_url": "https://api.deepseek.com",
            "model": m,
            "provider": "deepseek",
        }
    return None


def formatter_has_credentials() -> bool:
    return load_formatter_config() is not None


def build_openai_client(cfg: dict[str, Any]):
    import openai

    kwargs: dict[str, Any] = {
        "api_key": cfg["api_key"],
        "base_url": cfg["base_url"],
    }
    if cfg["provider"] == "openrouter":
        kwargs["default_headers"] = {
            "HTTP-Referer": os.environ.get("OPEN_ROUTER_HTTP_REFERER", "http://127.0.0.1"),
            "X-Title": os.environ.get("OPEN_ROUTER_APP_TITLE", "BITSAT LaTeX formatter"),
        }
    return openai.OpenAI(**kwargs)


def format_latex_fragment(
    tex_body: str,
    question_num: int,
    *,
    system_prompt: str,
    cfg: dict[str, Any] | None = None,
) -> str:
    """Single API call; caller handles retries."""
    try:
        import openai
    except ImportError as e:
        raise RuntimeError("pip install openai") from e
    c = cfg or load_formatter_config()
    if not c:
        raise RuntimeError("No OPEN_ROUTER_API_KEY or DEEPSEEK_API_KEY")
    client = build_openai_client(c)
    resp = client.chat.completions.create(
        model=c["model"],
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Question {question_num} — reformat this solution body:\n\n{tex_body}",
            },
        ],
        temperature=0.1,
        max_tokens=4096,
    )
    result = (resp.choices[0].message.content or "").strip()
    result = result.replace("```latex", "").replace("```", "").strip()
    if not result:
        raise RuntimeError("empty formatter response")
    return result
