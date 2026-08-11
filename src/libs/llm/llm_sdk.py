"""Lightweight SDK for probing LLM availability and switching model names."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from src.core.settings import load_settings
from src.libs.llm.base_llm import Message
from src.libs.llm.llm_factory import LLMFactory


class LLMProbe:
    """Probe an LLM provider and optionally update config to a working model."""

    def __init__(
        self,
        settings: Optional[Any] = None,
        settings_path: Optional[Path | str] = None,
        candidate_models: Optional[List[str]] = None,
    ) -> None:
        self.settings = settings or load_settings(settings_path or "config/settings.yaml")
        self.settings_path = Path(settings_path or "config/settings.yaml")
        self.candidate_models = candidate_models or [
            "deepseek-ai/DeepSeek-V3.2",
            "DeepSeek-V3.2",
            "deepseek-v4-pro",
            "deepseek-chat",
        ]

    def probe(self, prompt: str = "Hello", timeout: int = 60) -> Dict[str, Any]:
        """Try each candidate model until one succeeds."""
        original_model = getattr(self.settings.llm, "model", None)
        original_provider = getattr(self.settings.llm, "provider", None)
        original_base_url = getattr(self.settings.llm, "base_url", None)
        original_key = getattr(self.settings.llm, "api_key", None)

        last_error: Optional[str] = None
        for model_name in self.candidate_models:
            try:
                self.settings.llm.model = model_name
                self.settings.llm.provider = "openai"
                if getattr(self.settings.llm, "base_url", None) is None:
                    self.settings.llm.base_url = "https://api.siliconflow.cn/v1"
                if getattr(self.settings.llm, "api_key", None) is None:
                    self.settings.llm.api_key = os.getenv("OPENAI_API_KEY") or os.getenv("SILICONFLOW_API_KEY")
                llm = LLMFactory.create(self.settings)
                response = llm.chat([Message(role="user", content=prompt)], **{"max_tokens": 64})
                if getattr(response, "content", None):
                    self._persist_model(model_name)
                    return {
                        "ok": True,
                        "model": model_name,
                        "content": response.content,
                        "provider": self.settings.llm.provider,
                    }
            except Exception as exc:  # pragma: no cover - runtime path
                last_error = str(exc)

        self.settings.llm.model = original_model
        self.settings.llm.provider = original_provider
        self.settings.llm.base_url = original_base_url
        self.settings.llm.api_key = original_key
        return {"ok": False, "model": original_model, "error": last_error}

    def _persist_model(self, model_name: str) -> None:
        if not self.settings_path.exists():
            return
        with self.settings_path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            return
        llm_cfg = data.setdefault("llm", {})
        llm_cfg["model"] = model_name
        llm_cfg["provider"] = "openai"
        llm_cfg["base_url"] = "https://api.siliconflow.cn/v1"
        if "api_key" not in llm_cfg or not llm_cfg.get("api_key"):
            llm_cfg["api_key"] = os.getenv("OPENAI_API_KEY") or os.getenv("SILICONFLOW_API_KEY") or ""
        with self.settings_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(data, fh, allow_unicode=True, sort_keys=False)
