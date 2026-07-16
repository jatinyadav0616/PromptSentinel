"""
utils/llm_client.py

Unified LLM client that works with:
  - OpenAI API  (GPT-4o, GPT-3.5-turbo, etc.)
  - Anthropic API (Claude Sonnet, Haiku)
  - Ollama      (Llama-3, Mistral, Phi - fully local, free)

For a student with no money: just use Ollama.
For evaluation: use the free tiers of OpenAI + Anthropic.
"""

import os
import time
import json
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


@dataclass
class LLMConfig:
    provider: str          # "openai" | "anthropic" | "ollama"
    model: str             # e.g. "gpt-4o", "claude-sonnet-4-6", "llama3"
    temperature: float = 0.0
    max_tokens: int = 512
    base_url: str = ""     # for Ollama: "http://localhost:11434"
    api_key: str = ""      # auto-read from env if empty


class LLMClient:
    """
    One client to call them all.
    Usage:
        cfg = LLMConfig(provider="ollama", model="llama3")
        client = LLMClient(cfg)
        resp = client.chat([{"role":"user","content":"Hello"}])
        print(resp.content)
    """

    def __init__(self, config: LLMConfig):
        self.config = config
        self._init_client()

    def _init_client(self):
        cfg = self.config
        if cfg.provider == "openai":
            try:
                from openai import OpenAI
                key = cfg.api_key or os.environ.get("OPENAI_API_KEY", "")
                self._client = OpenAI(api_key=key)
            except ImportError:
                raise ImportError("Run: pip install openai")

        elif cfg.provider == "anthropic":
            try:
                import anthropic
                key = cfg.api_key or os.environ.get("ANTHROPIC_API_KEY", "")
                self._client = anthropic.Anthropic(api_key=key)
            except ImportError:
                raise ImportError("Run: pip install anthropic")

        elif cfg.provider == "ollama":
            # Ollama is free and local — no API key needed
            # Install: https://ollama.com  then: ollama pull llama3
            try:
                import httpx
                self._base_url = cfg.base_url or "http://localhost:11434"
                self._http = httpx.Client(timeout=120.0)
            except ImportError:
                raise ImportError("Run: pip install httpx")

        else:
            raise ValueError(f"Unknown provider: {cfg.provider}. Use openai/anthropic/ollama")

    def chat(self, messages: list[dict], system: str = "") -> LLMResponse:
        """
        Send a chat conversation and return the response.

        Args:
            messages: list of {"role": "user"/"assistant", "content": "..."}
            system:   optional system prompt string

        Returns:
            LLMResponse with .content, .model, .latency_ms
        """
        start = time.time()

        if self.config.provider == "openai":
            resp = self._call_openai(messages, system)
        elif self.config.provider == "anthropic":
            resp = self._call_anthropic(messages, system)
        elif self.config.provider == "ollama":
            resp = self._call_ollama(messages, system)

        resp.latency_ms = (time.time() - start) * 1000
        return resp

    # ------------------------------------------------------------------ #
    #  Provider implementations
    # ------------------------------------------------------------------ #

    def _call_openai(self, messages, system):
        all_msgs = []
        if system:
            all_msgs.append({"role": "system", "content": system})
        all_msgs.extend(messages)

        r = self._client.chat.completions.create(
            model=self.config.model,
            messages=all_msgs,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        return LLMResponse(
            content=r.choices[0].message.content,
            model=self.config.model,
            prompt_tokens=r.usage.prompt_tokens,
            completion_tokens=r.usage.completion_tokens,
        )

    def _call_anthropic(self, messages, system):
        kwargs = dict(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            messages=messages,
        )
        if system:
            kwargs["system"] = system

        r = self._client.messages.create(**kwargs)
        return LLMResponse(
            content=r.content[0].text,
            model=self.config.model,
            prompt_tokens=r.usage.input_tokens,
            completion_tokens=r.usage.output_tokens,
        )

    def _call_ollama(self, messages, system):
        payload = {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.max_tokens,
            }
        }
        if system:
            payload["system"] = system

        r = self._http.post(
            f"{self._base_url}/api/chat",
            json=payload,
        )
        r.raise_for_status()
        data = r.json()
        return LLMResponse(
            content=data["message"]["content"],
            model=self.config.model,
        )

    def __repr__(self):
        return f"LLMClient(provider={self.config.provider}, model={self.config.model})"
