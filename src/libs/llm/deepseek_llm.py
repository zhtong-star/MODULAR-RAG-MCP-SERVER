"""DeepSeek LLM implementation.

This module provides the DeepSeek LLM implementation that works with
DeepSeek's API. DeepSeek uses an OpenAI-compatible API format but with
its own endpoint and authentication.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from src.libs.llm.base_llm import BaseLLM, ChatResponse, Message


class DeepSeekLLMError(RuntimeError):
    """Raised when DeepSeek API call fails."""


class DeepSeekLLM(BaseLLM):
    """DeepSeek LLM provider implementation.
    
    This class implements the BaseLLM interface for DeepSeek's chat API.
    DeepSeek provides an OpenAI-compatible API with its own endpoint.
    
    Attributes:
        api_key: The API key for authentication.
        base_url: The base URL for the API.
        model: The model identifier to use.
        default_temperature: Default temperature for generation.
        default_max_tokens: Default max tokens for generation.
    
    Example:
        >>> from src.core.settings import load_settings
        >>> settings = load_settings('config/settings.yaml')
        >>> llm = DeepSeekLLM(settings)
        >>> response = llm.chat([Message(role='user', content='Hello')])
    """
    
    DEFAULT_BASE_URL = "https://api.deepseek.com"
    
    def __init__(
        self,
        settings: Any,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the DeepSeek LLM provider.
        
        Args:
            settings: Application settings containing LLM configuration.
            api_key: Optional API key override (falls back to env var DEEPSEEK_API_KEY).
            base_url: Optional base URL override.
            **kwargs: Additional configuration overrides.
        
        Raises:
            ValueError: If API key is not provided and not found in environment.
        """
        self.model = settings.llm.model
        self.default_temperature = settings.llm.temperature
        self.default_max_tokens = settings.llm.max_tokens
        
        # API key: explicit > settings > env var
        self.api_key = (
            api_key
            or getattr(settings.llm, 'api_key', None)
            or os.environ.get("DEEPSEEK_API_KEY")
        )
        if not self.api_key:
            raise ValueError(
                "DeepSeek API key not provided. Set in settings.yaml (llm.api_key), "
                "DEEPSEEK_API_KEY environment variable, or pass api_key parameter."
            )
        
        # Base URL: explicit > settings > env var > default
        self.base_url = (
            base_url
            or getattr(settings.llm, 'base_url', None)
            or os.environ.get("DEEPSEEK_BASE_URL")
            or self.DEFAULT_BASE_URL
        )
        
        # Store any additional kwargs for future use
        self._extra_config = kwargs
    
    def chat(
        self,
        messages: List[Message],
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """Generate a chat completion using DeepSeek API.
        
        Args:
            messages: List of conversation messages.
            trace: Optional TraceContext for observability (reserved for Stage F).
            **kwargs: Override parameters (temperature, max_tokens, etc.).
        
        Returns:
            ChatResponse with generated content and metadata.
        
        Raises:
            ValueError: If messages are invalid.
            DeepSeekLLMError: If API call fails.
        """
        # Validate input
        self.validate_messages(messages)
        
        # Prepare request parameters
        temperature = kwargs.get("temperature", self.default_temperature)
        max_tokens = kwargs.get("max_tokens", self.default_max_tokens)
        model = kwargs.get("model", self.model)
        
        # Convert messages to API format
        api_messages = [{"role": m.role, "content": m.content} for m in messages]
        
        # Make API call
        try:
            response_data = self._call_api(
                messages=api_messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            
            # Parse response
            content = response_data["choices"][0]["message"]["content"]
            usage = response_data.get("usage")
            
            return ChatResponse(
                content=content,
                model=response_data.get("model", model),
                usage=usage,
                raw_response=response_data,
            )
        except KeyError as e:
            raise DeepSeekLLMError(
                f"[DeepSeek] Unexpected response format: missing key {e}"
            ) from e
        except Exception as e:
            if isinstance(e, DeepSeekLLMError):
                raise
            raise DeepSeekLLMError(
                f"[DeepSeek] API call failed: {type(e).__name__}: {e}"
            ) from e
    
    # Retry configuration
    MAX_RETRIES = 2
    RETRY_DELAY_SECONDS = 1.0

    def _call_api(
        self,
        messages: List[Dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> Dict[str, Any]:
        """Make the actual API call to DeepSeek with retry logic.

        This method is separated to allow easy mocking in tests.

        Args:
            messages: Messages in API format.
            model: Model identifier.
            temperature: Generation temperature.
            max_tokens: Maximum tokens to generate.

        Returns:
            Raw API response as dictionary.

        Raises:
            DeepSeekLLMError: If the API call fails after all retries.
        """
        import time
        import httpx

        url = f"{self.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        last_error = None
        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                # Create a fresh client per attempt to avoid connection pool issues
                with httpx.Client(timeout=15.0) as client:
                    response = client.post(url, json=payload, headers=headers)

                    if response.status_code == 200:
                        return response.json()

                    error_detail = self._parse_error_response(response)

                    # Don't retry on 4xx errors (client errors) except 429 (rate limit)
                    if 400 <= response.status_code < 500 and response.status_code != 429:
                        raise DeepSeekLLMError(
                            f"[DeepSeek] API error (HTTP {response.status_code}): {error_detail}"
                        )

                    last_error = DeepSeekLLMError(
                        f"[DeepSeek] API error (HTTP {response.status_code}): {error_detail}"
                    )

            except (httpx.TimeoutException, httpx.RequestError) as e:
                last_error = DeepSeekLLMError(
                    f"[DeepSeek] Connection failed (attempt {attempt}/{self.MAX_RETRIES}): {type(e).__name__}: {e}"
                )
            except DeepSeekLLMError:
                raise  # Don't retry client errors

            # Wait before retry (shorter backoff)
            if attempt < self.MAX_RETRIES:
                time.sleep(self.RETRY_DELAY_SECONDS)

        raise last_error
    
    def _parse_error_response(self, response: Any) -> str:
        """Parse error details from API response.
        
        Args:
            response: The HTTP response object.
        
        Returns:
            Human-readable error message.
        """
        try:
            error_data = response.json()
            if "error" in error_data:
                error = error_data["error"]
                if isinstance(error, dict):
                    return error.get("message", str(error))
                return str(error)
            return response.text
        except Exception:
            return response.text or "Unknown error"
