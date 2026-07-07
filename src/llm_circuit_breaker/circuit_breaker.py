#!/usr/bin/env python3
"""
Production-grade async circuit breaker for LLM, voice, and HTTP API calls.

Implements error classification, exponential backoff with jitter, and a
half-open recovery state with admission control. Extracted from a production
voice-AI agent, where flaky upstream APIs (LLM, STT/TTS, HTTP) needed to fail
fast and recover cleanly without cascading.

IMPORTANT: Only wrap idempotent or safely retriable operations, or guard with
idempotency keys. Non-idempotent operations may cause duplicate side effects
when retried.
"""

import asyncio
import logging
import random
import time
from collections.abc import Awaitable
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, Optional, Tuple, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class CircuitState(Enum):
    """Circuit breaker states"""

    CLOSED = "closed"  # Normal operation
    OPEN = "open"  # Failing, reject calls
    HALF_OPEN = "half_open"  # Testing if service recovered


class ErrorType(Enum):
    """Error classification for retry logic"""

    RETRYABLE = "retryable"  # Temporary errors (429, 503, timeout)
    FATAL = "fatal"  # Permanent errors (401, 403, 404)
    UNKNOWN = "unknown"  # Unclassified errors


@dataclass
class CircuitBreakerConfig:
    """Configuration for circuit breaker behavior"""

    name: str = "default"
    failure_threshold: int = 5  # Consecutive failures before opening
    success_threshold: int = 2  # Successes in half-open before closing
    half_open_max_calls: int = 3  # Max concurrent trial calls while HALF_OPEN
    timeout: float = 60.0  # Seconds in open state before probing (half-open)
    max_attempts: int = 3  # Total attempts per call (1 initial + retries)
    base_delay: float = 0.1  # Base delay for exponential backoff
    max_delay: float = 30.0  # Max delay between retries
    jitter_factor: float = 0.1  # Jitter to prevent thundering herd
    on_state_change: Optional[Callable[[str, CircuitState, CircuitState], None]] = (
        None  # (name, old, new)
    )
    on_attempt: Optional[Callable[[str, int, str, Optional[float]], None]] = (
        None  # (name, attempt, outcome, elapsed_ms)
    )

    def __post_init__(self) -> None:
        if self.failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if self.success_threshold < 1:
            raise ValueError("success_threshold must be >= 1")
        if self.half_open_max_calls < 1:
            raise ValueError("half_open_max_calls must be >= 1")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.timeout < 0:
            raise ValueError("timeout must be >= 0")
        if self.base_delay < 0 or self.max_delay < 0:
            raise ValueError("base_delay and max_delay must be >= 0")


@dataclass
class CircuitBreakerStats:
    """Statistics for monitoring circuit breaker health"""

    total_calls: int = 0  # Upstream attempts made (includes retries)
    successful_calls: int = 0
    failed_calls: int = 0
    retried_calls: int = 0  # Number of retries actually scheduled
    circuit_opened_count: int = 0
    last_failure_time: Optional[float] = None  # Wall clock time for reporting
    consecutive_failures: int = 0
    consecutive_successes: int = 0


class CircuitBreaker:
    """
    Circuit breaker with exponential backoff and error classification.

    Safe for concurrent use from multiple asyncio tasks: all state mutations are
    guarded by an internal lock, retries re-check admission before each attempt,
    and user callbacks are invoked outside the lock so they cannot deadlock or
    corrupt breaker state.
    """

    def __init__(
        self,
        config: Optional[CircuitBreakerConfig] = None,
        error_classifier: Optional["ErrorClassifier"] = None,
    ):
        self.config = config or CircuitBreakerConfig()
        self.state = CircuitState.CLOSED
        self.stats = CircuitBreakerStats()
        self._state_lock = asyncio.Lock()
        self._last_open_time: Optional[float] = None  # Wall clock for reporting
        self._last_open_mono: Optional[float] = None  # Monotonic for math
        self._error_classifier = error_classifier or ErrorClassifier()
        self._half_open_calls = 0
        # Bumped every time we enter HALF_OPEN. Captured at admission so a slow
        # probe that finishes after the epoch changed is ignored, preventing a
        # stale probe from corrupting a freshly CLOSED (or re-OPENed) breaker.
        self._half_open_generation = 0

    # -- callback safety ----------------------------------------------------

    def _safe_on_attempt(self, attempt: int, outcome: str, elapsed_ms: Optional[float]) -> None:
        """Invoke the on_attempt hook without ever letting it affect the call."""
        if not self.config.on_attempt:
            return
        try:
            self.config.on_attempt(self.config.name, attempt, outcome, elapsed_ms)
        except Exception:  # noqa: BLE001 - a monitoring hook must never break the breaker
            logger.exception("on_attempt callback raised for circuit %s", self.config.name)

    def _safe_on_state_change(self, old: CircuitState, new: CircuitState) -> None:
        """Invoke the on_state_change hook (always called OUTSIDE the state lock)."""
        if not self.config.on_state_change:
            return
        try:
            self.config.on_state_change(self.config.name, old, new)
        except Exception:  # noqa: BLE001
            logger.exception("on_state_change callback raised for circuit %s", self.config.name)

    async def call(
        self,
        func: Callable[..., Awaitable[T]],
        *args,
        correlation_id: Optional[str] = None,
        call_timeout: Optional[float] = None,
        **kwargs,
    ) -> T:
        """
        Execute an async function with circuit-breaker protection.

        Raises:
            CircuitOpenError: If the circuit is open on entry, opens mid-retry,
                or is opened by another task while this call is backing off.
            Exception: The last upstream error if all attempts fail.
        """
        admitted_to_half_open = False
        admitted_generation: Optional[int] = None
        pending_state_change: Optional[Tuple[CircuitState, CircuitState]] = None
        reject: Optional[BaseException] = None

        async with self._state_lock:
            pending_state_change = self._check_state_transition()

            if self.state == CircuitState.OPEN:
                logger.warning(
                    "Circuit breaker OPEN",
                    extra={
                        "circuit": self.config.name,
                        "correlation_id": correlation_id,
                        "consecutive_failures": self.stats.consecutive_failures,
                    },
                )
                reject = CircuitOpenError(
                    f"Circuit {self.config.name} is OPEN after "
                    f"{self.stats.consecutive_failures} failures"
                )
            elif self.state == CircuitState.HALF_OPEN:
                if self._half_open_calls >= self.config.half_open_max_calls:
                    logger.warning(
                        "HALF_OPEN admission limit reached",
                        extra={
                            "circuit": self.config.name,
                            "correlation_id": correlation_id,
                            "half_open_calls": self._half_open_calls,
                            "max_calls": self.config.half_open_max_calls,
                        },
                    )
                    reject = CircuitOpenError(
                        f"Circuit {self.config.name} HALF_OPEN admission limit reached"
                    )
                else:
                    self._half_open_calls += 1
                    admitted_to_half_open = True
                    admitted_generation = self._half_open_generation

        # Fire transition callbacks + rejections OUTSIDE the lock.
        if pending_state_change:
            self._safe_on_state_change(*pending_state_change)
        if reject is not None:
            raise reject

        # A half-open probe gets exactly one attempt and carries its generation
        # so a slow completion can't corrupt a newer epoch. Normal calls have no
        # generation (None) and may retry while still CLOSED.
        half_open_gen = admitted_generation if admitted_to_half_open else None
        max_attempts = 1 if admitted_to_half_open else max(1, self.config.max_attempts)

        attempt = 0
        last_exception: Optional[BaseException] = None

        try:
            while True:
                attempt += 1

                # Before any retry, back off and re-check admission: another task
                # may have opened the breaker while we were sleeping.
                if attempt > 1:
                    delay = self._calculate_backoff_delay(attempt - 1)
                    logger.info(
                        f"Retry attempt {attempt} after {delay:.2f}s",
                        extra={
                            "circuit": self.config.name,
                            "correlation_id": correlation_id,
                            "attempt": attempt,
                            "delay": delay,
                        },
                    )
                    await asyncio.sleep(delay)
                    async with self._state_lock:
                        still_admitted = self.state == CircuitState.CLOSED
                        if still_admitted:
                            self.stats.retried_calls += 1
                    if not still_admitted:
                        raise CircuitOpenError(
                            f"Circuit {self.config.name} opened before retry"
                        ) from last_exception

                try:
                    start_time = time.monotonic()
                    if call_timeout:
                        result = await asyncio.wait_for(
                            func(*args, **kwargs), timeout=call_timeout
                        )
                    else:
                        result = await func(*args, **kwargs)
                    elapsed = (time.monotonic() - start_time) * 1000

                    await self._record_success(elapsed, correlation_id, half_open_gen)
                    self._safe_on_attempt(attempt, "success", elapsed)
                    return result

                except CircuitOpenError:
                    # If the wrapped function itself raised one, pass it through.
                    raise

                except asyncio.TimeoutError as e:
                    last_exception = e
                    logger.warning(
                        f"Call timed out after {call_timeout}s",
                        extra={
                            "circuit": self.config.name,
                            "correlation_id": correlation_id,
                            "attempt": attempt,
                        },
                    )
                    opened = await self._record_failure(e, correlation_id, half_open_gen)
                    self._safe_on_attempt(attempt, "timeout", None)
                    # Stop retrying if this failure opened the breaker or we're out
                    # of attempts; surface the real error.
                    if opened or attempt >= max_attempts:
                        raise
                    # else: loop to next attempt

                except Exception as e:
                    last_exception = e
                    error_type = self._error_classifier.classify(e)
                    logger.warning(
                        f"Call failed: {type(e).__name__}",
                        extra={
                            "circuit": self.config.name,
                            "correlation_id": correlation_id,
                            "attempt": attempt,
                            "error_type": error_type.value,
                            "error": str(e),
                        },
                    )
                    opened = await self._record_failure(e, correlation_id, half_open_gen)
                    self._safe_on_attempt(attempt, error_type.value, None)

                    if error_type == ErrorType.FATAL:
                        raise
                    if opened:
                        raise
                    if error_type == ErrorType.UNKNOWN and attempt >= 2:
                        # Be conservative: retry unknown errors at most once.
                        raise
                    if attempt >= max_attempts:
                        raise
                    # else: loop to next attempt

        finally:
            # Release the admission slot ONLY if we're still in the same
            # half-open epoch we were admitted into. A stale probe from a prior
            # generation must not decrement a newer epoch's admission count
            # (that reset already happened when the new epoch opened).
            if admitted_to_half_open:
                async with self._state_lock:
                    if (
                        self.state == CircuitState.HALF_OPEN
                        and admitted_generation == self._half_open_generation
                        and self._half_open_calls > 0
                    ):
                        self._half_open_calls -= 1

    def _calculate_backoff_delay(self, retry_index: int) -> float:
        """Exponential backoff with clamped jitter. retry_index is 1-based."""
        base = self.config.base_delay * (2 ** (retry_index - 1))
        capped = min(base, self.config.max_delay)

        j = min(self.config.jitter_factor, 0.99)  # Prevent >100% jitter
        jitter = random.uniform(-j, j)
        delay = capped * (1 + jitter)
        # Clamp AFTER jitter so max_delay is a true ceiling, never exceeded.
        return max(0.0, min(delay, self.config.max_delay))

    def _check_state_transition(self) -> Optional[Tuple[CircuitState, CircuitState]]:
        """
        Move OPEN -> HALF_OPEN once the open timeout has elapsed.

        Must be called while holding the state lock. Returns the (old, new)
        transition so the caller can fire callbacks OUTSIDE the lock, or None.
        """
        if self.state == CircuitState.OPEN:
            if (
                self._last_open_mono is not None
                and (time.monotonic() - self._last_open_mono) >= self.config.timeout
            ):
                old_state = self.state
                self.state = CircuitState.HALF_OPEN
                self.stats.consecutive_successes = 0
                self._half_open_calls = 0
                self._half_open_generation += 1

                logger.info(
                    f"Circuit {self.config.name} transitioning OPEN -> HALF_OPEN",
                    extra={"circuit": self.config.name},
                )
                return (old_state, self.state)
        return None

    async def _record_success(
        self,
        elapsed_ms: float,
        correlation_id: Optional[str],
        half_open_generation: Optional[int] = None,
    ) -> None:
        """Record a successful call and update state."""
        pending_state_change: Optional[Tuple[CircuitState, CircuitState]] = None
        async with self._state_lock:
            self.stats.total_calls += 1
            self.stats.successful_calls += 1

            # Ignore a stale half-open probe from a superseded epoch: it must not
            # count toward recovery of the current one.
            if (
                half_open_generation is not None
                and half_open_generation != self._half_open_generation
            ):
                return

            self.stats.consecutive_failures = 0
            self.stats.consecutive_successes += 1

            logger.debug(
                "Call succeeded",
                extra={
                    "circuit": self.config.name,
                    "correlation_id": correlation_id,
                    "elapsed_ms": elapsed_ms,
                    "state": self.state.value,
                },
            )

            if (
                self.state == CircuitState.HALF_OPEN
                and self.stats.consecutive_successes >= self.config.success_threshold
            ):
                old_state = self.state
                self.state = CircuitState.CLOSED
                self.stats.consecutive_failures = 0
                self._last_open_mono = None

                logger.info(
                    f"Circuit {self.config.name} transitioning HALF_OPEN -> CLOSED",
                    extra={
                        "circuit": self.config.name,
                        "consecutive_successes": self.stats.consecutive_successes,
                    },
                )
                pending_state_change = (old_state, self.state)

        if pending_state_change:
            self._safe_on_state_change(*pending_state_change)

    async def _record_failure(
        self,
        error: Exception,
        correlation_id: Optional[str],
        half_open_generation: Optional[int] = None,
    ) -> bool:
        """
        Record a failed call and update state.

        Returns True if this failure opened or re-opened the circuit, so the
        caller can stop retrying and fail fast.
        """
        pending_state_change: Optional[Tuple[CircuitState, CircuitState]] = None
        opened = False
        async with self._state_lock:
            self.stats.total_calls += 1
            self.stats.failed_calls += 1

            # Ignore a stale half-open probe from a superseded epoch.
            if (
                half_open_generation is not None
                and half_open_generation != self._half_open_generation
            ):
                return False

            self.stats.consecutive_failures += 1
            self.stats.consecutive_successes = 0
            self.stats.last_failure_time = time.time()

            if (
                self.state == CircuitState.CLOSED
                and self.stats.consecutive_failures >= self.config.failure_threshold
            ):
                old_state = self.state
                self.state = CircuitState.OPEN
                self._last_open_time = time.time()
                self._last_open_mono = time.monotonic()
                self.stats.circuit_opened_count += 1
                opened = True
                logger.error(
                    f"Circuit {self.config.name} transitioning CLOSED -> OPEN",
                    extra={
                        "circuit": self.config.name,
                        "correlation_id": correlation_id,
                        "consecutive_failures": self.stats.consecutive_failures,
                        "error": str(error),
                    },
                )
                pending_state_change = (old_state, self.state)

            elif self.state == CircuitState.HALF_OPEN:
                # Any probe failure sends us straight back to OPEN.
                old_state = self.state
                self.state = CircuitState.OPEN
                self._last_open_time = time.time()
                self._last_open_mono = time.monotonic()
                self.stats.circuit_opened_count += 1
                opened = True
                logger.warning(
                    f"Circuit {self.config.name} transitioning HALF_OPEN -> OPEN",
                    extra={
                        "circuit": self.config.name,
                        "correlation_id": correlation_id,
                        "error": str(error),
                    },
                )
                pending_state_change = (old_state, self.state)

        if pending_state_change:
            self._safe_on_state_change(*pending_state_change)
        return opened

    def get_stats(self) -> Dict[str, Any]:
        """Get circuit breaker statistics for monitoring."""
        success_rate = (
            self.stats.successful_calls / self.stats.total_calls
            if self.stats.total_calls > 0
            else 0
        )

        return {
            "name": self.config.name,
            "state": self.state.value,
            "total_calls": self.stats.total_calls,
            "successful_calls": self.stats.successful_calls,
            "failed_calls": self.stats.failed_calls,
            "retried_calls": self.stats.retried_calls,
            "success_rate": round(success_rate, 3),
            "consecutive_failures": self.stats.consecutive_failures,
            "consecutive_successes": self.stats.consecutive_successes,
            "circuit_opened_count": self.stats.circuit_opened_count,
            "last_open_ts": self._last_open_time,
            "last_failure_ts": self.stats.last_failure_time,
            "half_open_calls": self._half_open_calls
            if self.state == CircuitState.HALF_OPEN
            else 0,
        }

    async def reset(self) -> None:
        """Reset circuit breaker to closed state (for testing/recovery)."""
        pending_state_change: Optional[Tuple[CircuitState, CircuitState]] = None
        async with self._state_lock:
            old_state = self.state
            self.state = CircuitState.CLOSED
            self.stats.consecutive_failures = 0
            self.stats.consecutive_successes = 0
            self._last_open_time = None
            self._last_open_mono = None
            self._half_open_calls = 0

            logger.info(f"Circuit {self.config.name} manually reset to CLOSED")
            if old_state != CircuitState.CLOSED:
                pending_state_change = (old_state, self.state)

        if pending_state_change:
            self._safe_on_state_change(*pending_state_change)

    async def record_success(
        self, elapsed_ms: float = 0.0, correlation_id: Optional[str] = None
    ) -> None:
        """
        Manually record a success.
        Useful for streaming or other complex flows where the `call` wrapper
        isn't sufficient.
        """
        await self._record_success(elapsed_ms, correlation_id)

    async def record_failure(
        self, error: Exception, correlation_id: Optional[str] = None
    ) -> bool:
        """
        Manually record a failure. Returns True if it opened/reopened the circuit.
        Useful for streaming or other complex flows where the `call` wrapper
        isn't sufficient.
        """
        return await self._record_failure(error, correlation_id)


class ErrorClassifier:
    """Classifies exceptions as retryable or fatal"""

    def __init__(self):
        # HTTP status codes that are retryable
        self.retryable_status_codes = {
            429,  # Too Many Requests
            500,  # Internal Server Error
            502,  # Bad Gateway
            503,  # Service Unavailable
            504,  # Gateway Timeout
            520,  # Cloudflare unknown error
            521,  # Web server is down
            522,  # Connection timed out
            524,  # A timeout occurred
        }

        # HTTP status codes that are fatal (don't retry)
        self.fatal_status_codes = {
            400,  # Bad Request
            401,  # Unauthorized
            403,  # Forbidden
            404,  # Not Found
            405,  # Method Not Allowed
            409,  # Conflict
            410,  # Gone
            422,  # Unprocessable Entity
        }

        # Exception types that are retryable
        self.retryable_exceptions = {
            "TimeoutError",
            "ConnectionError",
            "ConnectionResetError",
            "BrokenPipeError",
            "TemporaryError",
            "TransientError",
            "EOFError",
            "ServerDisconnectedError",  # aiohttp
            "RemoteProtocolError",  # httpx
        }

    def classify(self, error: Exception) -> ErrorType:
        """Classify an exception as retryable, fatal, or unknown."""
        error_name = type(error).__name__

        # TimeoutError is always retryable
        if isinstance(error, asyncio.TimeoutError):
            return ErrorType.RETRYABLE

        # Check for HTTP status codes in exception (various attribute names)
        status_code = None

        if hasattr(error, "status_code"):
            status_code = error.status_code
        elif hasattr(error, "status"):
            sc = getattr(error, "status", None)
            if isinstance(sc, int):
                status_code = sc
        elif hasattr(error, "response"):
            resp = error.response
            status_code = getattr(resp, "status_code", None) or getattr(
                resp, "status", None
            )

        if status_code:
            if status_code in self.retryable_status_codes:
                return ErrorType.RETRYABLE
            elif status_code in self.fatal_status_codes:
                return ErrorType.FATAL

        if error_name in self.retryable_exceptions:
            return ErrorType.RETRYABLE

        error_msg = str(error).lower()
        if "timeout" in error_msg:
            return ErrorType.RETRYABLE

        if any(
            phrase in error_msg
            for phrase in [
                "rate limit",
                "too many requests",
                "throttl",
                "quota exceeded",
            ]
        ):
            return ErrorType.RETRYABLE

        return ErrorType.UNKNOWN


class OpenAIErrorClassifier(ErrorClassifier):
    """OpenAI-style error classification (also fits OpenAI-compatible APIs)."""

    def classify(self, error: Exception) -> ErrorType:
        base_result = super().classify(error)
        if base_result != ErrorType.UNKNOWN:
            return base_result

        error_msg = str(error).lower()

        if any(
            phrase in error_msg
            for phrase in [
                "server_error",
                "rate_limit",
                "engine_overloaded",
                "overloaded",
                "bad_gateway",
                "service_unavailable",
                "capacity",
            ]
        ):
            return ErrorType.RETRYABLE

        if any(
            phrase in error_msg
            for phrase in [
                "invalid_api_key",
                "insufficient_quota",
                "invalid_model",
                "context_length_exceeded",
                "invalid_request",
            ]
        ):
            return ErrorType.FATAL

        # Dropped WebSocket / connection errors are retryable (common for
        # streaming speech-to-speech APIs).
        if any(
            phrase in error_msg
            for phrase in [
                "websocket closed",
                "connection reset",
                "connection refused",
                "network unreachable",
            ]
        ):
            return ErrorType.RETRYABLE

        return ErrorType.UNKNOWN


class CircuitOpenError(Exception):
    """Raised when the circuit breaker is open (or opens mid-call)."""

    pass


# Global registry so each dependency (llm, stt, tts, ...) gets its own breaker.
CIRCUIT_BREAKERS: Dict[str, CircuitBreaker] = {}


def get_circuit_breaker(
    name: str,
    config: Optional[CircuitBreakerConfig] = None,
    error_classifier: Optional[ErrorClassifier] = None,
) -> CircuitBreaker:
    """
    Get or create a circuit breaker by name.

    Args:
        name: Circuit breaker name (e.g., "stt", "llm", "tts").
        config: Optional configuration.
        error_classifier: Optional custom error classifier.

    Returns:
        A CircuitBreaker instance (shared per name).
    """
    if name not in CIRCUIT_BREAKERS:
        if config is None:
            config = CircuitBreakerConfig(name=name)
        CIRCUIT_BREAKERS[name] = CircuitBreaker(config, error_classifier)
    return CIRCUIT_BREAKERS[name]


def reset_all_breakers() -> None:
    """
    Reset all circuit breakers by clearing the registry.
    Useful for tests and when you need a fresh start.
    """
    CIRCUIT_BREAKERS.clear()


class ChaosMonkey:
    """Inject failures for testing circuit breaker behavior."""

    def __init__(
        self, failure_rate: float = 0.0, error_type: ErrorType = ErrorType.RETRYABLE
    ):
        self.failure_rate = failure_rate
        self.error_type = error_type
        self.enabled = False

    def maybe_fail(self) -> None:
        """Randomly fail based on the configured rate."""
        if self.enabled and random.random() < self.failure_rate:
            if self.error_type == ErrorType.RETRYABLE:
                raise ChaosRetryableError("Chaos monkey induced retryable failure")
            else:
                raise ChaosFatalError("Chaos monkey induced fatal failure")


class ChaosRetryableError(Exception):
    """Chaos exception that should be retried."""

    status_code = 503


class ChaosFatalError(Exception):
    """Chaos exception that should not be retried."""

    status_code = 403


# Global chaos monkey for testing
CHAOS = ChaosMonkey()
