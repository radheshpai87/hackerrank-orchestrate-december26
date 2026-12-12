"""Thin, auditable wrapper around the Gemini API.

* Credentials come only from the environment (``GEMINI_API_KEY``), optionally
  loaded from an uncommitted ``code/.env`` file.
* Every call is recorded (model, tokens, latency, cache hit) for the usage report.
* Responses are cached on disk by a hash of (model, request), which makes a re-run
  of the same inputs deterministic and free. ``--no-cache`` bypasses the cache.
* Retries with exponential backoff on rate limits and transient server errors.
  If the model stays unavailable, the caller gets an ``LLMUnavailable``
  exception; nothing is fabricated here.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

CODE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(CODE_DIR / ".env")
load_dotenv(CODE_DIR.parent / ".env")
if os.environ.get("CAMPAIGN_AGENT_ENV_FILE"):  # optional explicit path to an uncommitted env file
    load_dotenv(os.environ["CAMPAIGN_AGENT_ENV_FILE"])

CACHE_DIR = Path(os.environ.get("CAMPAIGN_AGENT_CACHE", CODE_DIR / ".cache" / "llm"))
DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.6-flash")
VISION_MODEL = os.environ.get("GEMINI_VISION_MODEL", DEFAULT_MODEL)
# Free-tier keys have small per-model daily request quotas. When a model's daily quota is exhausted, the call
# moves to the next model in the pool (each has its own quota). Configure with GEMINI_MODEL_POOL (comma list).
MODEL_POOL = [m.strip() for m in os.environ.get(
    "GEMINI_MODEL_POOL",
    "gemini-3.6-flash,gemini-3.5-flash,gemini-3.8-flash,gemini-3.7-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite").split(",") if m.strip()]
EXHAUSTED_FILE = CODE_DIR / ".cache" / "exhausted_models.json"

# USD per 1M tokens (input, output). Override with GEMINI_PRICE_IN / GEMINI_PRICE_OUT.
PRICES = {
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-3-pro-preview": (2.00, 12.00),
}
# Assumed list prices for the 3.x flash family (USD / 1M tokens). This run used the free tier, so the
# actual billed cost was $0; the estimate shows what the same tokens would cost on paid tier.
PRICES.update({"gemini-3.5-flash-lite": (0.10, 0.40), "gemini-3.1-flash-lite": (0.10, 0.40),
               "gemini-3.5-flash": (0.50, 3.00), "gemini-3.6-flash": (0.50, 3.00), "gemini-3.7-flash": (0.50, 3.00),
               "gemini-3.8-flash": (0.50, 3.00)})


class LLMUnavailable(RuntimeError):
    pass


@dataclass
class Usage:
    calls: dict = field(default_factory=dict)  # model -> {"calls","cached","in","out","latency"}
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, model: str, tin: int, tout: int, latency: float, cached: bool) -> None:
        with self.lock:
            m = self.calls.setdefault(model, {"calls": 0, "cached_calls": 0, "input_tokens": 0, "output_tokens": 0, "latency_s": 0.0})
            m["calls"] += 1
            m["cached_calls"] += int(cached)
            m["input_tokens"] += tin
            m["output_tokens"] += tout
            m["latency_s"] += latency

    def snapshot(self) -> dict:
        with self.lock:
            return json.loads(json.dumps(self.calls))


USAGE = Usage()


def price_for(model: str) -> tuple[float, float]:
    if os.environ.get("GEMINI_PRICE_IN") and os.environ.get("GEMINI_PRICE_OUT"):
        return float(os.environ["GEMINI_PRICE_IN"]), float(os.environ["GEMINI_PRICE_OUT"])
    for k in sorted(PRICES, key=len, reverse=True):
        if model.startswith(k):
            return PRICES[k]
    return PRICES["gemini-2.5-flash"]


_client = None
_client_lock = threading.Lock()


# Optional OpenAI-compatible provider for the text reasoning calls (e.g. NVIDIA Nemotron on build.nvidia.com or
# OpenRouter). Off unless LLM_PROVIDER=openai_compat. Image/video inspection always stays on Gemini (and is cached).
PROVIDER = os.environ.get("LLM_PROVIDER", "gemini").strip().lower()
COMPAT_BASE_URL = os.environ.get("OPENAI_COMPAT_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/")
COMPAT_MODEL = os.environ.get("OPENAI_COMPAT_MODEL", "nvidia/llama-3.3-nemotron-super-49b-v1.5")


def _compat_key() -> str | None:
    return os.environ.get("OPENAI_COMPAT_API_KEY") or os.environ.get("NVIDIA_API_KEY") or os.environ.get("OPENROUTER_API_KEY")


def available() -> bool:
    if PROVIDER == "openai_compat":
        return bool(_compat_key())
    return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))


def _contents_text(contents) -> tuple[str, bool]:
    """Flatten google.genai Content objects to text; report whether any non-text part (media) is present."""
    texts, media = [], False
    for c in contents:
        d = c.model_dump(mode="json", exclude_none=True) if hasattr(c, "model_dump") else c
        for part in d.get("parts", []):
            if part.get("text"):
                texts.append(part["text"])
            elif part:
                media = True
    return "\n\n".join(texts), media


def _extract_json(text: str) -> str:
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t.strip())
    i, j = t.find("{"), t.rfind("}")
    return t[i:j + 1] if i >= 0 and j > i else t


def _strip_nullable(x):
    """Gemini-style "nullable" -> JSON-schema type unions accepted by guided decoding."""
    if isinstance(x, dict):
        y = {k: _strip_nullable(v) for k, v in x.items() if k != "nullable"}
        if x.get("nullable") and isinstance(y.get("type"), str):
            y["type"] = [y["type"], "null"]
        return y
    if isinstance(x, list):
        return [_strip_nullable(v) for v in x]
    return x


def _compat_call(contents, *, system: str | None, schema: dict | None, temperature: float, timeout_s: int) -> dict:
    import urllib.error
    import urllib.request
    text, _ = _contents_text(contents)
    sys_msg = (system or "") + ("\n\nReturn ONLY one JSON object that validates against this JSON schema (no prose, no code "
                                "fences):\n" + json.dumps(schema) if schema else "")
    body = {"model": COMPAT_MODEL, "temperature": temperature, "max_tokens": int(os.environ.get("OPENAI_COMPAT_MAX_TOKENS", "16000")),
            "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": text}]}
    if schema:
        # schema-constrained decoding (OpenAI-style json_schema); Gemini "nullable" converted to type unions
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "output", "schema": _strip_nullable(schema),
                                                                            "strict": False}}
    if "nvidia.com" in COMPAT_BASE_URL:
        body["nvext"] = {"max_thinking_tokens": int(os.environ.get("OPENAI_COMPAT_MAX_THINKING", "4096"))}
    req = urllib.request.Request(f"{COMPAT_BASE_URL}/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {_compat_key()}", "Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            d = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{e.code} {e.read().decode(errors='replace')[:300]}") from e
    out_text = d["choices"][0]["message"].get("content") or ""
    u = d.get("usage") or {}
    return {"text": _extract_json(out_text) if schema else out_text, "function_calls": [], "raw_parts": [],
            "usage": {"input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0),
                      "latency_s": round(time.time() - t0, 2)}, "model": COMPAT_MODEL, "cached": False}


def client():
    global _client
    with _client_lock:
        if _client is None:
            if not available():
                raise LLMUnavailable("GEMINI_API_KEY is not set (put it in code/.env or the environment)")
            from google import genai
            _client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
        return _client


_ex_lock = threading.Lock()


def _today() -> str:
    # free-tier daily quotas reset at midnight Pacific time
    return time.strftime("%Y-%m-%d", time.gmtime(time.time() - 8 * 3600))


def exhausted() -> set:
    try:
        d = json.loads(EXHAUSTED_FILE.read_text())
        return set(d.get(_today(), []))
    except Exception:
        return set()


def mark_exhausted(model: str) -> None:
    with _ex_lock:
        try:
            d = json.loads(EXHAUSTED_FILE.read_text())
        except Exception:
            d = {}
        d = {_today(): sorted(set(d.get(_today(), [])) | {model})}
        EXHAUSTED_FILE.parent.mkdir(parents=True, exist_ok=True)
        EXHAUSTED_FILE.write_text(json.dumps(d))


def pool(preferred: str | None = None) -> list[str]:
    ex = exhausted()
    order = ([preferred] if preferred else []) + [m for m in MODEL_POOL if m != preferred]
    return [m for m in order if m not in ex]


def _key(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _cache_get(k: str):
    p = CACHE_DIR / k[:2] / f"{k}.json"
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return None
    return None


def _cache_put(k: str, value: dict) -> None:
    p = CACHE_DIR / k[:2] / f"{k}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(value))
    tmp.replace(p)


USE_CACHE = os.environ.get("CAMPAIGN_AGENT_NO_CACHE") != "1"


class QuotaExhausted(LLMUnavailable):
    pass


def generate(contents, *, model: str | None = None, cache_tag: str = "", **kw) -> dict:
    """Call the preferred model; on daily-quota exhaustion rotate through the model pool.

    The cache key uses a logical cache_tag (not the model) so that a cached answer is reused regardless of which
    pool model produced it.
    """
    last = None
    for m in pool(model or DEFAULT_MODEL):
        try:
            return _generate_one(contents, model=m, cache_tag=cache_tag, **kw)
        except QuotaExhausted as e:
            mark_exhausted(m)
            last = e
            continue
    raise LLMUnavailable(f"all models in the pool are exhausted or failing: {last}")


def _generate_one(contents, *, system: str | None = None, model: str | None = None, schema: dict | None = None,
                  tools: list | None = None, temperature: float = 0.0, max_retries: int = 5, timeout_s: int = 300,
                  cache_tag: str = "") -> dict:
    """One model call. ``contents`` is a list of google.genai Content objects or dicts.

    Returns {"text", "function_calls", "raw_parts", "usage", "cached"}.
    """
    from google.genai import types

    model = model or DEFAULT_MODEL
    ser = [c.model_dump(mode="json", exclude_none=True) if hasattr(c, "model_dump") else c for c in contents]
    payload = {"system": system, "contents": ser, "schema": schema, "temperature": temperature,
               "tools": [t.model_dump(mode="json", exclude_none=True) if hasattr(t, "model_dump") else t for t in (tools or [])],
               "tag": cache_tag}
    _, has_media = _contents_text(contents)
    compat = PROVIDER == "openai_compat" and not tools and not has_media
    if compat:
        payload["provider"] = f"openai_compat:v2:{COMPAT_MODEL}"  # never replay answers from another provider
        model = COMPAT_MODEL
    k = _key(payload)
    if USE_CACHE:
        hit = _cache_get(k)
        if hit is not None:
            USAGE.add(hit.get("model") or model, hit["usage"]["input_tokens"], hit["usage"]["output_tokens"], 0.0, cached=True)
            hit["cached"] = True
            return hit

    cfg = dict(temperature=temperature, system_instruction=system,
               http_options=types.HttpOptions(timeout=timeout_s * 1000))
    if schema is not None:
        cfg["response_mime_type"] = "application/json"
        cfg["response_json_schema"] = schema
    if tools:
        cfg["tools"] = tools
        cfg["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)
    if model and "2.5" in model:
        cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=int(os.environ.get("GEMINI_THINKING_BUDGET", "2048")))
    config = types.GenerateContentConfig(**cfg)

    if compat:
        last = None
        for attempt in range(max_retries):
            try:
                out = _compat_call(contents, system=system, schema=schema, temperature=temperature, timeout_s=timeout_s)
                USAGE.add(model, out["usage"]["input_tokens"], out["usage"]["output_tokens"], out["usage"]["latency_s"], cached=False)
                ok = bool(out["text"])
                if schema and ok:
                    try:
                        json.loads(out["text"])
                    except json.JSONDecodeError:
                        ok = False  # never cache an unparseable structured answer
                if USE_CACHE and ok:
                    _cache_put(k, out)
                return out
            except Exception as e:  # noqa: BLE001
                last = e
                if attempt < max_retries - 1 and any(x in str(e) for x in ("429", "500", "502", "503", "504", "timed out", "Timeout")):
                    time.sleep(min(60, (2 ** attempt) * 2 + random.random() * 2))
                    continue
                break
        raise LLMUnavailable(f"openai-compatible call failed: {type(last).__name__}: {str(last)[:300]}")

    last = None
    for attempt in range(max_retries):
        t0 = time.time()
        try:
            resp = client().models.generate_content(model=model, contents=contents, config=config)
            lat = time.time() - t0
            um = resp.usage_metadata
            tin = (um.prompt_token_count or 0) if um else 0
            tout = ((um.candidates_token_count or 0) + (getattr(um, "thoughts_token_count", 0) or 0)) if um else 0
            parts = []
            if resp.candidates and resp.candidates[0].content and resp.candidates[0].content.parts:
                parts = resp.candidates[0].content.parts
            fcalls = [{"name": p.function_call.name, "args": dict(p.function_call.args or {})} for p in parts if p.function_call]
            text = "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False))
            out = {"text": text, "function_calls": fcalls,
                   "raw_parts": [p.model_dump(mode="json", exclude_none=True) for p in parts],
                   "usage": {"input_tokens": tin, "output_tokens": tout, "latency_s": round(lat, 2)},
                   "model": model, "cached": False}
            USAGE.add(model, tin, tout, lat, cached=False)
            if USE_CACHE and (text or fcalls):
                _cache_put(k, out)
            return out
        except Exception as e:  # noqa: BLE001 - classify below
            last = e
            msg = str(e)
            if "PerDay" in msg or "limit: 0" in msg or ("RESOURCE_EXHAUSTED" in msg and "FreeTier" in msg and "PerMinute" not in msg):
                raise QuotaExhausted(f"{model}: daily quota exhausted") from e
            if "404" in msg and "NOT_FOUND" in msg:
                raise QuotaExhausted(f"{model}: not available") from e
            retryable = any(s in msg for s in ("429", "RESOURCE_EXHAUSTED", "500", "502", "503", "504", "UNAVAILABLE",
                                                "DEADLINE", "timed out", "Timeout", "overloaded", "INTERNAL"))
            if not retryable or attempt == max_retries - 1:
                break
            time.sleep(min(60, (2 ** attempt) * 2 + random.random() * 2))
    raise LLMUnavailable(f"model call failed after retries: {type(last).__name__}: {str(last)[:300]}")


def generate_json(contents, *, schema: dict, system: str | None = None, model: str | None = None, cache_tag: str = "",
                  temperature: float = 0.0) -> tuple[dict, dict]:
    """Structured call. Returns (parsed_json, meta). Retries once on invalid JSON."""
    for attempt in range(2):
        out = generate(contents, system=system, model=model, schema=schema, temperature=temperature,
                       cache_tag=f"{cache_tag}#json{attempt}")
        try:
            return json.loads(out["text"]), out
        except json.JSONDecodeError:
            continue
    raise LLMUnavailable("model returned invalid JSON twice")
