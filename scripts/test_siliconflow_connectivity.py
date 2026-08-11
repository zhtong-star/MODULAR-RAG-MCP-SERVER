from __future__ import annotations

import base64
import io
from pathlib import Path

from src.core.settings import load_settings
from src.libs.embedding.embedding_factory import EmbeddingFactory
from src.libs.llm.base_llm import Message
from src.libs.llm.llm_factory import LLMFactory
from src.libs.llm.base_vision_llm import ImageInput


def main() -> None:
    settings = load_settings('config/settings.yaml')
    print('LLM_CONFIG', settings.llm.provider, settings.llm.model, settings.llm.base_url)
    print('EMBEDDING_CONFIG', settings.embedding.provider, settings.embedding.model, settings.embedding.base_url)
    print('VISION_CONFIG', settings.vision_llm.provider, settings.vision_llm.model, settings.vision_llm.base_url)

    # LLM
    try:
        llm = LLMFactory.create(settings)
        resp = llm.chat([Message(role='user', content='请只回复ok')], max_tokens=32)
        print('LLM_OK', resp.content)
    except Exception as exc:
        print('LLM_ERR', repr(exc))

    # Embedding
    try:
        emb = EmbeddingFactory.create(settings)
        vecs = emb.embed(['hello world'])
        print('EMBED_OK', len(vecs), len(vecs[0]), vecs[0][:5])
    except Exception as exc:
        print('EMBED_ERR', repr(exc))

    # Vision
    try:
        vision = LLMFactory.create_vision_llm(settings)
        img_bytes = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAACklEQVR4nGMAAQABAA4A4xYwXgAAAABJRU5ErkJggg==')
        image = ImageInput(bytes=img_bytes, mime_type='image/png')
        resp = vision.chat_with_image('请描述这张图', image, max_tokens=64)
        print('VISION_OK', resp.content)
    except Exception as exc:
        print('VISION_ERR', repr(exc))


if __name__ == '__main__':
    main()
