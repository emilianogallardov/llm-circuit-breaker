"""llm-circuit-breaker: an async circuit breaker for LLM, voice, and HTTP API calls."""

from .circuit_breaker import (
    ChaosMonkey,
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitBreakerStats,
    CircuitOpenError,
    CircuitState,
    ErrorClassifier,
    ErrorType,
    OpenAIErrorClassifier,
    get_circuit_breaker,
    reset_all_breakers,
)

__version__ = "0.1.0"

__all__ = [
    "CircuitBreaker",
    "CircuitBreakerConfig",
    "CircuitBreakerStats",
    "CircuitState",
    "CircuitOpenError",
    "ErrorType",
    "ErrorClassifier",
    "OpenAIErrorClassifier",
    "ChaosMonkey",
    "get_circuit_breaker",
    "reset_all_breakers",
]
