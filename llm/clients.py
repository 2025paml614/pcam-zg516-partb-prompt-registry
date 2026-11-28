"""Inference clients. All return the same LLMResponse so the harness is provider-agnostic.

* OllamaClient       - native /api/chat (local or Colab). Supports `think` (bool or low/medium/high),
                       per-request num_ctx, seed and token counts.
* OpenAICompatClient - /v1/chat/completions on hosted open-weight endpoints (OpenRouter, Groq, Together,
                       vLLM, LM Studio). API key read from an environment variable named in the config.
* MockClient         - offline test double that replays golden answers (oracle) or injects realistic
                       format faults (noisy). Used only by tests and dry runs; never reported as results.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

OLLAMA_OPTION_KEYS = {"temperature", "top_p", "top_k", "seed", "num_ctx", "repeat_penalty", "min_p"}


@dataclass
class LLMResponse:
    content: str
    thinking: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_s: float = 0.0
    finish_reason: str | None = None
    error: str | None = None


class OllamaClient:
    def __init__(self, model: str, base_url: str = "http://localhost:11434", timeout_s: int = 900,
                 options: dict | None = None, keep_alive: str = "30m", retries: int = 2):
        self.model, self.base_url, self.timeout = model, base_url.rstrip("/"), timeout_s
        self.options, self.keep_alive, self.retries = dict(options or {}), keep_alive, retries

    def chat(self, messages: list[dict], params: dict, meta: dict | None = None) -> LLMResponse:
        p = dict(params)
        options = dict(self.options)
        for k in list(p):
            if k in OLLAMA_OPTION_KEYS:
                options[k] = p.pop(k)
        if "max_tokens" in p:
            options["num_predict"] = p.pop("max_tokens")
        payload: dict[str, Any] = {
            "model": self.model, "messages": messages, "stream": False,
            "options": options, "keep_alive": self.keep_alive,
        }
        if "think" in p:
            payload["think"] = p.pop("think")
        if "format" in p:
            payload["format"] = p.pop("format")
        last_err = None
        for attempt in range(self.retries + 1):
            t0 = time.perf_counter()
            try:
                r = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
                latency = time.perf_counter() - t0
                if r.status_code != 200:
                    last_err = f"HTTP {r.status_code}: {r.text[:300]}"
                    if r.status_code < 500:
                        break
                    time.sleep(2 * (attempt + 1))
                    continue
                data = r.json()
                msg = data.get("message") or {}
                return LLMResponse(
                    content=msg.get("content") or "",
                    thinking=msg.get("thinking") or "",
                    input_tokens=data.get("prompt_eval_count"),
                    output_tokens=data.get("eval_count"),
                    latency_s=latency,
                    finish_reason=data.get("done_reason"),
                )
            except requests.RequestException as e:
                last_err = f"{type(e).__name__}: {e}"
                time.sleep(2 * (attempt + 1))
        return LLMResponse(content="", error=last_err)


class OpenAICompatClient:
    def __init__(self, model: str, base_url: str, api_key_env: str | None = None, timeout_s: int = 600,
                 think_style: str = "none", extra_body: dict | None = None, retries: int = 2):
        self.model, self.base_url, self.timeout = model, base_url.rstrip("/"), timeout_s
        self.api_key = os.environ.get(api_key_env, "") if api_key_env else ""
        if api_key_env and not self.api_key:
            raise RuntimeError(f"environment variable {api_key_env} is not set")
        self.think_style, self.extra_body, self.retries = think_style, dict(extra_body or {}), retries

    def chat(self, messages: list[dict], params: dict, meta: dict | None = None) -> LLMResponse:
        p = dict(params)
        think = p.pop("think", None)
        p.pop("num_ctx", None)
        payload: dict[str, Any] = {"model": self.model, "messages": messages, **self.extra_body}
        for k in ("temperature", "top_p", "max_tokens", "seed"):
            if k in p:
                payload[k] = p.pop(k)
        if think is not None:
            if self.think_style == "openrouter":
                payload["reasoning"] = {"enabled": False} if think is False else (
                    {"effort": think} if isinstance(think, str) else {"enabled": True})
            elif self.think_style == "reasoning_effort" and isinstance(think, str):
                payload["reasoning_effort"] = think
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        last_err = None
        for attempt in range(self.retries + 1):
            t0 = time.perf_counter()
            try:
                r = requests.post(f"{self.base_url}/chat/completions", json=payload, headers=headers, timeout=self.timeout)
                latency = time.perf_counter() - t0
                if r.status_code != 200:
                    last_err = f"HTTP {r.status_code}: {r.text[:300]}"
                    if r.status_code in (429,) or r.status_code >= 500:
                        time.sleep(5 * (attempt + 1))
                        continue
                    break
                data = r.json()
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                usage = data.get("usage") or {}
                return LLMResponse(
                    content=msg.get("content") or "",
                    thinking=msg.get("reasoning") or msg.get("reasoning_content") or "",
                    input_tokens=usage.get("prompt_tokens"),
                    output_tokens=usage.get("completion_tokens"),
                    latency_s=latency,
                    finish_reason=choice.get("finish_reason"),
                )
            except requests.RequestException as e:
                last_err = f"{type(e).__name__}: {e}"
                time.sleep(2 * (attempt + 1))
        return LLMResponse(content="", error=last_err)


class MockClient:
    """Offline double. oracle = golden answer; noisy = golden answer with a deterministic format fault
    on the first attempt (fences+prose, think tags, broken JSON, wrong type, invented field), fixed on retry."""

    def __init__(self, mode: str = "oracle", golden_path: str | Path | None = None):
        self.mode = mode
        path = Path(golden_path or Path(__file__).resolve().parents[1] / "data" / "golden_set.jsonl")
        self.expected = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                for pid, exp in rec["expected"].items():
                    self.expected[(rec["case_id"], pid)] = exp

    def chat(self, messages: list[dict], params: dict, meta: dict | None = None) -> LLMResponse:
        meta = meta or {}
        exp = self.expected.get((meta.get("case_id"), meta.get("prompt_id")))
        if exp is None:
            return LLMResponse(content="I cannot help with that.", latency_s=0.01)
        good = json.dumps(exp, ensure_ascii=False)
        content = good
        if self.mode == "noisy" and meta.get("attempt", 1) == 1:
            k = int(hashlib.md5(f"{meta.get('case_id')}{meta.get('prompt_id')}".encode()).hexdigest(), 16) % 6
            if k == 0:
                content = f"Here is the result:\n```json\n{good}\n```"
            elif k == 1:
                content = f"<think>Checking the rules step by step.</think>\n{good}"
            elif k == 2:
                content = good[:-1] + ",}"  # trailing comma -> local JSON repair
            elif k == 3:
                bad = dict(exp)
                if "confidence" in bad:
                    bad["confidence"] = "high"
                else:
                    bad["verdict"] = "ok"
                content = json.dumps(bad)
            elif k == 4:
                content = json.dumps({**exp, "notes": "added by the model"})  # invented field
        words = sum(len(m["content"]) for m in messages) // 4
        return LLMResponse(content=content, input_tokens=words, output_tokens=len(content) // 4,
                           latency_s=0.01, finish_reason="stop")


def make_client(cfg: dict, defaults: dict | None = None):
    defaults = defaults or {}
    provider = cfg["provider"]
    timeout = cfg.get("timeout_s", defaults.get("timeout_s", 900))
    if provider == "ollama":
        options = {**defaults.get("ollama_options", {}), **cfg.get("ollama_options", {})}
        base = os.environ.get("OLLAMA_HOST_URL", cfg.get("base_url", "http://localhost:11434"))
        return OllamaClient(cfg["model"], base, timeout, options)
    if provider == "openai_compat":
        return OpenAICompatClient(cfg["model"], cfg["base_url"], cfg.get("api_key_env"), timeout,
                                  cfg.get("think_style", "none"), cfg.get("extra_body"))
    if provider == "mock":
        return MockClient(cfg.get("mode", "oracle"))
    raise ValueError(f"unknown provider {provider}")
