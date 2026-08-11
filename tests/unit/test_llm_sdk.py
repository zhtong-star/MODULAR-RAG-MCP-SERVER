from types import SimpleNamespace

from src.libs.llm.base_llm import ChatResponse
from src.libs.llm.llm_sdk import LLMProbe


class FakeLLM:
    def __init__(self, model: str):
        self.model = model

    def chat(self, messages, trace=None, **kwargs):
        if self.model == "bad-model":
            raise RuntimeError("invalid model")
        return ChatResponse(content="ok", model=self.model, usage=None, raw_response={})


def test_probe_tries_next_model_when_first_fails(monkeypatch, tmp_path):
    settings = SimpleNamespace(
        llm=SimpleNamespace(
            provider="openai",
            model="bad-model",
            temperature=0.0,
            max_tokens=128,
            api_key="test-key",
            base_url="https://api.siliconflow.cn/v1",
        )
    )

    def fake_create(settings_obj):
        return FakeLLM(settings_obj.llm.model)

    monkeypatch.setattr("src.libs.llm.llm_sdk.LLMFactory.create", fake_create)

    config_file = tmp_path / "settings.yaml"
    config_file.write_text(
        "llm:\n  provider: openai\n  model: bad-model\n",
        encoding="utf-8",
    )

    probe = LLMProbe(settings=settings, settings_path=config_file)
    result = probe.probe(prompt="hello")

    assert result["ok"] is True
    assert result["model"] == "deepseek-ai/DeepSeek-V3.2"
    assert config_file.read_text(encoding="utf-8").count("model:") >= 1
