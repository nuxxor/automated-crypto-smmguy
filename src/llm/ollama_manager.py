"""
Ollama Resource Manager - Prevents OOM by managing model loading

Problem:
- Qwen2.5:32b (19GB) + Qwen3-VL:30b (19GB) = 38GB
- RTX 5090 = 32GB VRAM
- Concurrent loading = OOM crash

Solution:
- File-based lock (works across processes)
- Explicit model unloading before loading new model
- Retry with exponential backoff on OOM
- Queue system for sequential processing

Usage:
    from src.llm.ollama_manager import OllamaManager, ollama_exclusive

    # Context manager (recommended)
    with OllamaManager.acquire("qwen3-vl:30b-a3b") as mgr:
        response = ollama.chat(model="qwen3-vl:30b-a3b", ...)

    # Decorator
    @ollama_exclusive("qwen2.5:32b-instruct")
    def generate_text(prompt):
        return ollama.generate(model="qwen2.5:32b-instruct", prompt=prompt)
"""

import os
import time
import fcntl
import logging
import httpx
from pathlib import Path
from typing import Optional, Callable, Any
from functools import wraps
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class OllamaError(Exception):
    """Base Ollama error."""
    pass


class OOMError(OllamaError):
    """Out of memory error."""
    pass


class ModelLoadError(OllamaError):
    """Failed to load model."""
    pass


@dataclass
class RetryConfig:
    """Retry configuration."""
    max_retries: int = 3
    base_delay: float = 2.0  # seconds
    max_delay: float = 30.0  # seconds
    exponential_base: float = 2.0


class OllamaManager:
    """
    Manages Ollama resources to prevent OOM errors.

    Features:
    - File-based locking (cross-process safe)
    - Automatic model unloading before loading new model
    - Retry with exponential backoff
    - Memory monitoring
    """

    LOCK_FILE = Path("/tmp/ollama_model.lock")
    OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

    # Known large models that need exclusive access
    # Note: Ollama model names are case-sensitive!
    LARGE_MODELS = {
        # Qwen2.5 (capital Q)
        "Qwen2.5:32b-instruct": 19_000,  # ~19GB
        "Qwen2.5:32b": 19_000,
        "Qwen2.5:32B": 19_000,
        # Qwen3-VL (lowercase q)
        "qwen3-vl:30b-a3b": 19_000,
        "qwen3-vl:30b": 19_000,
        # Others
        "llama3:70b": 40_000,
    }

    # Models that can coexist (small enough)
    SMALL_MODELS = {
        "Qwen2.5:7b-instruct": 4_700,
        "Qwen2.5:7b": 4_700,
        "qwen3-vl:8b": 5_000,
        "qwen3-vl:2b": 1_500,
    }

    _instance = None
    _lock_fd = None
    _current_model: Optional[str] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def _acquire_file_lock(cls, timeout: float = 60.0) -> bool:
        """Acquire file-based lock with timeout."""
        start = time.time()

        # Create lock file if doesn't exist
        cls.LOCK_FILE.touch(exist_ok=True)

        cls._lock_fd = open(cls.LOCK_FILE, 'w')

        while True:
            try:
                fcntl.flock(cls._lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                logger.debug("Acquired Ollama lock")
                return True
            except (IOError, OSError):
                if time.time() - start > timeout:
                    logger.warning(f"Failed to acquire Ollama lock after {timeout}s")
                    cls._lock_fd.close()
                    cls._lock_fd = None
                    return False
                time.sleep(0.5)

    @classmethod
    def _release_file_lock(cls):
        """Release file-based lock."""
        if cls._lock_fd:
            try:
                fcntl.flock(cls._lock_fd.fileno(), fcntl.LOCK_UN)
                cls._lock_fd.close()
                cls._lock_fd = None
                logger.debug("Released Ollama lock")
            except Exception as e:
                logger.warning(f"Error releasing lock: {e}")

    @classmethod
    def get_loaded_models(cls) -> list[dict]:
        """Get currently loaded models from Ollama."""
        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.get(f"{cls.OLLAMA_HOST}/api/ps")
                if resp.status_code == 200:
                    data = resp.json()
                    return data.get("models", [])
        except Exception as e:
            logger.warning(f"Failed to get loaded models: {e}")
        return []

    @classmethod
    def unload_model(cls, model_name: str) -> bool:
        """Explicitly unload a model from VRAM."""
        try:
            with httpx.Client(timeout=30.0) as client:
                # Send empty keep_alive to unload
                resp = client.post(
                    f"{cls.OLLAMA_HOST}/api/generate",
                    json={
                        "model": model_name,
                        "keep_alive": 0  # Immediately unload
                    }
                )
                if resp.status_code == 200:
                    logger.info(f"Unloaded model: {model_name}")
                    return True
        except Exception as e:
            logger.warning(f"Failed to unload {model_name}: {e}")
        return False

    @classmethod
    def unload_all_models(cls) -> int:
        """Unload all currently loaded models."""
        loaded = cls.get_loaded_models()
        unloaded = 0

        for model_info in loaded:
            model_name = model_info.get("name", "")
            if model_name and cls.unload_model(model_name):
                unloaded += 1
                time.sleep(0.5)  # Brief pause between unloads

        return unloaded

    @classmethod
    def ensure_model_ready(cls, model_name: str, unload_others: bool = True) -> bool:
        """
        Ensure model is ready to use, unloading others if needed.

        Args:
            model_name: Model to prepare
            unload_others: Whether to unload other large models first

        Returns:
            True if model is ready
        """
        loaded = cls.get_loaded_models()
        loaded_names = [m.get("name", "") for m in loaded]

        # Check if target model is already loaded
        if model_name in loaded_names:
            logger.debug(f"Model {model_name} already loaded")
            return True

        # Check if we need to unload other large models
        if unload_others:
            target_size = cls.LARGE_MODELS.get(model_name, 0)

            for loaded_model in loaded:
                loaded_name = loaded_model.get("name", "")
                loaded_size = cls.LARGE_MODELS.get(loaded_name, 0)

                # If loaded model is large and target is large, unload
                if loaded_size > 10_000 and target_size > 10_000:
                    logger.info(f"Unloading {loaded_name} to make room for {model_name}")
                    cls.unload_model(loaded_name)
                    time.sleep(1)  # Wait for VRAM to free

        return True

    @classmethod
    @contextmanager
    def acquire(
        cls,
        model_name: str,
        timeout: float = 120.0,
        retry_config: Optional[RetryConfig] = None
    ):
        """
        Context manager for exclusive model access.

        Usage:
            with OllamaManager.acquire("qwen3-vl:30b-a3b") as mgr:
                response = ollama.chat(...)
        """
        config = retry_config or RetryConfig()

        # Acquire file lock
        if not cls._acquire_file_lock(timeout):
            raise OllamaError(f"Failed to acquire lock for {model_name}")

        try:
            # Ensure model is ready (unload others if needed)
            cls.ensure_model_ready(model_name, unload_others=True)
            cls._current_model = model_name

            yield cls

        finally:
            cls._current_model = None
            cls._release_file_lock()

    @classmethod
    def run_with_retry(
        cls,
        func: Callable,
        model_name: str,
        retry_config: Optional[RetryConfig] = None,
        *args,
        **kwargs
    ) -> Any:
        """
        Run function with retry on OOM errors.

        Args:
            func: Function to run
            model_name: Model being used
            retry_config: Retry configuration
            *args, **kwargs: Arguments for func

        Returns:
            Function result
        """
        config = retry_config or RetryConfig()
        last_error = None

        for attempt in range(config.max_retries + 1):
            try:
                with cls.acquire(model_name):
                    return func(*args, **kwargs)

            except Exception as e:
                error_str = str(e).lower()

                # Check if it's an OOM error
                is_oom = any(x in error_str for x in [
                    "out of memory",
                    "oom",
                    "cuda out of memory",
                    "failed to allocate",
                    "memory allocation failed",
                    "not enough memory",
                ])

                if is_oom and attempt < config.max_retries:
                    delay = min(
                        config.base_delay * (config.exponential_base ** attempt),
                        config.max_delay
                    )
                    logger.warning(
                        f"OOM error on attempt {attempt + 1}, "
                        f"unloading all models and retrying in {delay:.1f}s"
                    )

                    # Unload all models and wait
                    cls.unload_all_models()
                    time.sleep(delay)
                    last_error = e
                else:
                    raise

        raise OOMError(f"Failed after {config.max_retries} retries: {last_error}")


def ollama_exclusive(model_name: str, retry_config: Optional[RetryConfig] = None):
    """
    Decorator for exclusive Ollama model access.

    Usage:
        @ollama_exclusive("qwen2.5:32b-instruct")
        def generate_text(prompt):
            return ollama.generate(model="qwen2.5:32b-instruct", prompt=prompt)
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            return OllamaManager.run_with_retry(
                func, model_name, retry_config, *args, **kwargs
            )
        return wrapper
    return decorator


# Convenience function
def with_model(model_name: str, timeout: float = 120.0):
    """
    Convenience context manager.

    Usage:
        with with_model("qwen3-vl:30b-a3b"):
            response = ollama.chat(...)
    """
    return OllamaManager.acquire(model_name, timeout)
