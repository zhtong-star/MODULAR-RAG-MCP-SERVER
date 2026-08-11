from __future__ import annotations

from src.core.settings import load_settings
from src.libs.llm.llm_factory import LLMFactory
from src.libs.llm.base_vision_llm import ImageInput


def main():
    settings = load_settings("config/settings.yaml")
    print("Vision provider:", settings.vision_llm.provider)
    print("Vision model:", settings.vision_llm.model)
    try:
        vision = LLMFactory.create_vision_llm(settings)
        # 1x1 PNG base64
        tiny_png_base64 = (
            'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR4nGNgYAAAAAMAASsJTYQAAAAASUVORK5CYII='
        )
        img = ImageInput(base64=tiny_png_base64, mime_type='image/png')
        resp = vision.chat_with_image("Describe image", img)
        print("Vision OK. Response model:", resp.model)
        print("Vision content (first 200 chars):", resp.content[:200])
    except Exception as e:
        print("Vision probe failed:", repr(e))


if __name__ == '__main__':
    main()
