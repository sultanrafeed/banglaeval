"""Model backends.

Two backends cover everything you need:

* `OpenAICompatBackend` - talks to any OpenAI-compatible /chat/completions
  endpoint. That includes OpenRouter, Groq, Together, DeepInfra, Fireworks,
  and a locally running vLLM server. No GPU required on your machine.
* `LocalHFBackend` - transformers + torch, for open-weight models you want to
  run yourself on a Kaggle/Colab GPU session.

Both expose the same `.generate(prompt) -> (text, latency_s, usage)` contract,
so `generate.py` never needs to know which one it is holding.
"""

from __future__ import annotations

import os
import time
from typing import Any, Protocol


class Backend(Protocol):
    model_id: str

    def generate(self, prompt: str) -> tuple[str, float, dict[str, Any]]: ...


class OpenAICompatBackend:
    def __init__(
        self,
        model_id: str,
        api_model: str,
        base_url: str = "https://openrouter.ai/api/v1",
        api_key_env: str = "OPENROUTER_API_KEY",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        system_prompt: str | None = None,
    ) -> None:
        from openai import OpenAI  # imported lazily; keeps CI dependency-free

        key = os.environ.get(api_key_env)
        if not key:
            raise RuntimeError(f"environment variable {api_key_env} is not set")
        self.model_id = model_id
        self.api_model = api_model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt
        self._client = OpenAI(base_url=base_url, api_key=key)

    def generate(self, prompt: str) -> tuple[str, float, dict[str, Any]]:
        messages: list[dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})

        started = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=self.api_model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        latency = time.perf_counter() - started
        usage = resp.usage.model_dump() if getattr(resp, "usage", None) else {}
        return (resp.choices[0].message.content or "").strip(), latency, usage


class LocalHFBackend:
    """For GPU sessions (Kaggle T4 x2 / P100, Colab). 4-bit by default."""

    def __init__(
        self,
        model_id: str,
        hf_name: str,
        max_new_tokens: int = 512,
        load_in_4bit: bool = True,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(hf_name)

        kwargs: dict[str, Any] = {"device_map": "auto", "dtype": torch.float16}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
        self.model = AutoModelForCausalLM.from_pretrained(hf_name, **kwargs)
        self.model.eval()

    def generate(self, prompt: str) -> tuple[str, float, dict[str, Any]]:
        import torch

        chat = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True
        )
        enc = self.tokenizer(text, return_tensors="pt").to(self.model.device)

        started = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        latency = time.perf_counter() - started
        completion = self.tokenizer.decode(
            out[0][enc["input_ids"].shape[-1] :], skip_special_tokens=True
        )
        n_new = int(out.shape[-1] - enc["input_ids"].shape[-1])
        return completion.strip(), latency, {"completion_tokens": n_new}


def build_backend(spec: dict[str, Any]) -> Backend:
    kind = spec.get("backend", "openai_compat")
    args = {k: v for k, v in spec.items() if k != "backend"}
    if kind == "openai_compat":
        return OpenAICompatBackend(**args)
    if kind == "local_hf":
        return LocalHFBackend(**args)
    raise ValueError(f"unknown backend {kind!r}")
