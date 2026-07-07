"""
Example: protect a flaky async API call (e.g. an LLM completion) with a
circuit breaker + automatic retry/backoff.

Run: python examples/protect_openai_call.py
"""

import asyncio

from llm_circuit_breaker import (
    CircuitBreakerConfig,
    CircuitOpenError,
    OpenAIErrorClassifier,
    get_circuit_breaker,
)


class FakeRateLimitError(Exception):
    """Pretend upstream 429 — retryable."""

    status_code = 429


# Simulate an outage: the upstream is down for the first 3 (real) calls, then recovers.
_state = {"calls": 0}


async def flaky_llm_call(prompt: str) -> str:
    """Down for the first 3 (actual) calls, healthy afterwards — so you can watch
    the breaker OPEN, fail fast, then recover through HALF_OPEN. Note: fail-fast
    rejections never reach here, so only real attempts count toward the outage."""
    await asyncio.sleep(0.02)
    _state["calls"] += 1
    if _state["calls"] <= 3:
        raise FakeRateLimitError("openai: rate_limit_exceeded")
    return f"completion for: {prompt}"


async def main() -> None:
    # One breaker per upstream dependency. Tune thresholds to taste.
    breaker = get_circuit_breaker(
        "openai-chat",
        config=CircuitBreakerConfig(
            name="openai-chat",
            failure_threshold=3,   # open after 3 consecutive failures
            success_threshold=1,   # close after 1 success in half-open
            timeout=1.0,           # stay open 1s before testing recovery
            max_attempts=1,        # one attempt per call (keep the demo legible)
            base_delay=0.05,
            on_state_change=lambda name, old, new: print(
                f"[{name}] {old.value} -> {new.value}"
            ),
        ),
        error_classifier=OpenAIErrorClassifier(),
    )

    for i in range(12):
        try:
            result = await breaker.call(flaky_llm_call, f"request #{i}")
            print(f"ok:   {result}")
        except CircuitOpenError as e:
            print(f"skip: circuit open, failing fast ({e})")
        except Exception as e:  # noqa: BLE001 - demo
            print(f"fail: {type(e).__name__}: {e}")
        await asyncio.sleep(0.2)

    print("\nfinal stats:", breaker.get_stats())


if __name__ == "__main__":
    asyncio.run(main())
