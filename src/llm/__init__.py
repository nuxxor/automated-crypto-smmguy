"""
LLM Module - Local model management with OOM protection.

Components:
- OllamaManager: Resource manager for safe model switching
- ollama_exclusive: Decorator for exclusive model access
- with_model: Context manager shortcut
"""

from .ollama_manager import (
    OllamaManager,
    OllamaError,
    OOMError,
    ModelLoadError,
    RetryConfig,
    ollama_exclusive,
    with_model,
)
from .openai_compat import (
    OpenAICompatClient,
    OpenAICompatError,
    ChatMessage,
    ChatResponse,
)

__all__ = [
    "OllamaManager",
    "OllamaError",
    "OOMError",
    "ModelLoadError",
    "RetryConfig",
    "ollama_exclusive",
    "with_model",
    "OpenAICompatClient",
    "OpenAICompatError",
    "ChatMessage",
    "ChatResponse",
]
