"""Ollama Embedding implementation for local embedding models.

This module provides the Ollama Embedding implementation that works with
locally running Ollama instances. Ollama enables running embedding models like
nomic-embed-text, mxbai-embed-large, etc. on local hardware.

Performance optimizations:
- Batch API: Uses ``POST /api/embed`` with ``"input"`` array when available
- Parallel fallback: ThreadPoolExecutor for concurrent single-text requests
- Configurable concurrency via ``_MAX_CONCURRENT``
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

from src.libs.embedding.base_embedding import BaseEmbedding

_logger = logging.getLogger(__name__)


class OllamaEmbeddingError(RuntimeError):
    """Raised when Ollama Embeddings API call fails.

    This exception provides clear error messages without exposing
    sensitive configuration details like internal URLs.
    """


class OllamaEmbedding(BaseEmbedding):
    """Ollama Embedding provider implementation for local embedding.

    This class implements the BaseEmbedding interface for Ollama's embeddings API,
    enabling local embedding generation without cloud dependencies.

    Two strategies are used (in order):
    1. **Batch API** (Ollama >= 0.1.28): ``POST /api/embed`` with ``"input": [...]``
       sends all texts in a single request — ideal for large batches.
    2. **Parallel single-text** fallback: ThreadPoolExecutor sends up to
       ``_MAX_CONCURRENT`` requests concurrently to ``POST /api/embeddings``.

    Attributes:
        base_url: The base URL for the Ollama server (default: http://localhost:11434).
        model: The model identifier to use (e.g., 'nomic-embed-text').
        timeout: Request timeout in seconds.
        dimension: The dimensionality of embeddings produced by this model.

    Example:
        >>> from src.core.settings import load_settings
        >>> settings = load_settings('config/settings.yaml')
        >>> embedding = OllamaEmbedding(settings)
        >>> vectors = embedding.embed(["hello world", "test"])
    """

    DEFAULT_BASE_URL = "http://localhost:11434"
    DEFAULT_TIMEOUT = 120.0
    DEFAULT_DIMENSION = 768

    # Maximum concurrent single-text requests when batch API is unavailable.
    _MAX_CONCURRENT = 10

    def __init__(
        self,
        settings: Any,
        base_url: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the Ollama Embedding provider.

        Args:
            settings: Application settings containing Embedding configuration.
            base_url: Optional base URL override.
            timeout: Optional timeout override for requests.
            **kwargs: Additional configuration overrides.

        Raises:
            ValueError: If required configuration is missing.
        """
        self.model = settings.embedding.model

        # Base URL: explicit > settings > env var > default
        self.base_url = (
            base_url
            or getattr(settings.embedding, 'base_url', None)
            or os.environ.get("OLLAMA_BASE_URL")
            or self.DEFAULT_BASE_URL
        )

        self.timeout = timeout or self.DEFAULT_TIMEOUT
        self.dimension = getattr(settings.embedding, 'dimensions', self.DEFAULT_DIMENSION)
        self._extra_config = kwargs

    def embed(
        self,
        texts: List[str],
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> List[List[float]]:
        """Generate embeddings for a batch of texts using Ollama API.

        Uses the batch API (``POST /api/embed``) when available, falling back
        to parallel single-text requests for older Ollama versions.

        Args:
            texts: List of text strings to embed. Must not be empty.
            trace: Optional TraceContext for observability.
            **kwargs: Additional parameters (reserved for future use).

        Returns:
            List of embedding vectors (one per input text).

        Raises:
            ValueError: If texts list is empty or contains invalid entries.
            OllamaEmbeddingError: If ALL strategies fail.
        """
        self.validate_texts(texts)

        try:
            import httpx
        except ImportError as e:
            raise OllamaEmbeddingError(
                "httpx library is required for Ollama Embedding. "
                "Install with: pip install httpx"
            ) from e

        import time as _time

        # ── Strategy 1: Batch API (Ollama >= 0.1.28) ──
        batch_url = f"{self.base_url}/api/embed"
        try:
            with httpx.Client(timeout=self.timeout, trust_env=False) as client:
                response = client.post(batch_url, json={
                    "model": self.model,
                    "input": texts,
                })
                if response.status_code == 200:
                    result = response.json()
                    if "embeddings" in result and len(result["embeddings"]) == len(texts):
                        _logger.debug(
                            "Ollama batch embed: %d texts in 1 request (%.1fs)",
                            len(texts), response.elapsed.total_seconds(),
                        )
                        return result["embeddings"]
        except Exception:
            _logger.debug("Ollama batch API unavailable, using parallel single-text fallback")

        # ── Strategy 2: Parallel single-text requests ──
        max_workers = min(self._MAX_CONCURRENT, len(texts))
        _logger.debug(
            "Parallel embed: %d texts with %d concurrent workers", len(texts), max_workers,
        )
        embeddings: List[Optional[List[float]]] = [None] * len(texts)
        max_retries = 3

        def _embed_one(idx: int, text: str):
            """Embed a single text with retries. Returns (idx, vector_or_error)."""
            url = f"{self.base_url}/api/embeddings"
            payload: Dict[str, Any] = {"model": self.model, "prompt": text}
            last_error: Optional[Exception] = None

            for attempt in range(max_retries):
                try:
                    with httpx.Client(timeout=self.timeout, trust_env=False) as client:
                        resp = client.post(url, json=payload)
                        resp.raise_for_status()
                        result = resp.json()
                        if "embedding" in result:
                            return (idx, result["embedding"])
                        last_error = OllamaEmbeddingError(
                            f"Unexpected response format: keys={list(result.keys())}"
                        )
                        break
                except httpx.HTTPStatusError as e:
                    last_error = e
                    if attempt < max_retries - 1 and e.response.status_code >= 500:
                        _time.sleep(2.0 * (attempt + 1))
                        continue
                    break
                except (httpx.ConnectError, httpx.TimeoutException, httpx.RequestError) as e:
                    last_error = e
                    if attempt < max_retries - 1:
                        _time.sleep(2.0 * (attempt + 1))
                        continue
                    break
                except (KeyError, ValueError, TypeError) as e:
                    last_error = e
                    break

            return (idx, last_error)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_embed_one, i, t): i for i, t in enumerate(texts)}
            for future in as_completed(futures):
                idx, result = future.result()
                if isinstance(result, Exception):
                    raise OllamaEmbeddingError(
                        f"Failed to embed text at index {idx}: {result}"
                    ) from result
                embeddings[idx] = result

        # Belt-and-suspenders: all positions must be filled
        if any(e is None for e in embeddings):
            raise OllamaEmbeddingError("Some embeddings failed — result list has gaps")

        return embeddings  # type: ignore[return-value]

    def get_dimension(self) -> int:
        """Get the dimensionality of embeddings produced by this provider.

        Returns:
            The vector dimension configured for this instance.

        Note:
            Common dimensions for local models:
            - nomic-embed-text: 768
            - mxbai-embed-large: 1024
            - bge-m3: 1024
        """
        return self.dimension
