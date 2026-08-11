from __future__ import annotations

from src.libs.llm.llm_sdk import LLMProbe


if __name__ == "__main__":
    probe = LLMProbe()
    result = probe.probe(prompt="请回复一个简短的确认信息。")
    print(result)
