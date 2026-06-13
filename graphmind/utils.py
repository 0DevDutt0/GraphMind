import logging
import time
import threading
import functools
from typing import Callable, TypeVar

F = TypeVar("F", bound=Callable)


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False  # prevent double-printing via root logger
    return logger


class RateLimiter:
    def __init__(self, requests_per_minute: int):
        self._delay = 60.0 / requests_per_minute
        self._lock = threading.Lock()
        self._last_call = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            if elapsed < self._delay:
                time.sleep(self._delay - elapsed)
            self._last_call = time.monotonic()


def _is_rate_limit(exc: Exception) -> bool:
    # openai SDK: openai.RateLimitError; anthropic SDK: anthropic.RateLimitError
    # Both carry status_code=429 and the class name contains "RateLimit"
    return "ratelimit" in type(exc).__name__.lower() or getattr(exc, "status_code", 0) == 429


def _is_server_error(exc: Exception) -> bool:
    return getattr(exc, "status_code", 0) >= 500


def retry_with_backoff(max_retries: int = 3, base_delay: float = 2.0):
    def decorator(fn: F) -> F:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            log = get_logger("retry")
            for attempt in range(max_retries):
                try:
                    return fn(*args, **kwargs)
                except Exception as exc:
                    retryable = _is_rate_limit(exc) or _is_server_error(exc)
                    if not retryable or attempt == max_retries - 1:
                        raise
                    sleep_time = base_delay * (2 ** attempt)
                    label = "Rate limit" if _is_rate_limit(exc) else f"Server error {getattr(exc, 'status_code', '?')}"
                    log.warning(f"{label} — retrying in {sleep_time:.1f}s (attempt {attempt + 1}/{max_retries})")
                    time.sleep(sleep_time)
        return wrapper  # type: ignore
    return decorator


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    max_chars = max_tokens * 4
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n[... truncated ...]"
