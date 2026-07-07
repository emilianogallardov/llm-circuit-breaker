"""Decoupled tests for the standalone llm-circuit-breaker package."""

import asyncio

import pytest

from llm_circuit_breaker import (
    ChaosMonkey,
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitOpenError,
    CircuitState,
    ErrorClassifier,
    ErrorType,
    get_circuit_breaker,
    reset_all_breakers,
)


# --- helpers ---------------------------------------------------------------

class RetryableError(Exception):
    status_code = 503


class FatalError(Exception):
    status_code = 403


async def ok(value="ok"):
    return value


def always_raise(exc):
    async def _fn():
        raise exc
    return _fn


def fail_then_succeed(exc, fail_times):
    calls = {"n": 0}

    async def _fn():
        if calls["n"] < fail_times:
            calls["n"] += 1
            raise exc
        return "recovered"

    return _fn


def fast_config(**overrides):
    base = dict(
        name="test",
        failure_threshold=2,
        success_threshold=1,
        max_attempts=1,
        base_delay=0.0,
        max_delay=0.01,
        jitter_factor=0.0,
        timeout=0.0,  # OPEN -> HALF_OPEN on the very next call (deterministic)
    )
    base.update(overrides)
    return CircuitBreakerConfig(**base)


async def open_the_circuit(cb):
    """Drive a breaker to OPEN via failure_threshold failed calls."""
    for _ in range(cb.config.failure_threshold):
        with pytest.raises((RetryableError, CircuitOpenError)):
            await cb.call(always_raise(RetryableError("boom")))
    assert cb.state == CircuitState.OPEN


# --- closed state ----------------------------------------------------------

async def test_success_passes_through():
    cb = CircuitBreaker(fast_config())
    assert await cb.call(ok, "hello") == "hello"
    assert cb.state == CircuitState.CLOSED
    assert cb.stats.successful_calls == 1


async def test_opens_after_threshold_failures():
    cb = CircuitBreaker(fast_config(failure_threshold=2, timeout=60.0))
    for _ in range(2):
        with pytest.raises(RetryableError):
            await cb.call(always_raise(RetryableError("boom")))
    assert cb.state == CircuitState.OPEN
    assert cb.stats.circuit_opened_count == 1


async def test_open_circuit_fails_fast():
    cb = CircuitBreaker(fast_config(failure_threshold=2, timeout=60.0))
    await open_the_circuit(cb)
    # OPEN — next call is rejected without invoking the function.
    with pytest.raises(CircuitOpenError):
        await cb.call(ok)


# --- REGRESSION: bug #1 — retries must stop once the breaker opens ----------

async def test_retry_that_opens_circuit_does_not_return_success():
    """
    Regression for the classic retry/state-machine bug: if a call's own retries
    trip the breaker OPEN, it must NOT keep retrying and return a late success.
    """
    cb = CircuitBreaker(fast_config(failure_threshold=2, max_attempts=5, timeout=60.0))

    calls = {"n": 0}

    async def fail_twice_then_ok():
        calls["n"] += 1
        if calls["n"] <= 2:
            raise RetryableError("transient")
        return "recovered"

    # Attempt 1 fails, attempt 2 fails -> consecutive_failures hits threshold 2
    # -> breaker OPENs. It must stop and surface the real error, NOT proceed to
    # the 3rd (succeeding) attempt.
    with pytest.raises(RetryableError):
        await cb.call(fail_twice_then_ok)

    assert cb.state == CircuitState.OPEN
    assert calls["n"] == 2  # the 3rd (succeeding) attempt must never happen
    assert cb.stats.successful_calls == 0
    # And now that it's OPEN, the next call is rejected without invoking anything.
    with pytest.raises(CircuitOpenError):
        await cb.call(fail_twice_then_ok)
    assert calls["n"] == 2


async def test_retry_succeeds_when_below_threshold():
    cb = CircuitBreaker(fast_config(failure_threshold=5, max_attempts=3, timeout=60.0))
    result = await cb.call(fail_then_succeed(RetryableError("transient"), fail_times=1))
    assert result == "recovered"
    assert cb.state == CircuitState.CLOSED
    assert cb.stats.successful_calls == 1
    assert cb.stats.retried_calls == 1  # exactly one retry was scheduled


async def test_retried_calls_not_incremented_on_final_attempt():
    """max_attempts=1 => no retry should ever be counted."""
    cb = CircuitBreaker(fast_config(failure_threshold=10, max_attempts=1, timeout=60.0))
    with pytest.raises(RetryableError):
        await cb.call(always_raise(RetryableError("boom")))
    assert cb.stats.retried_calls == 0


# --- recovery (half-open) --------------------------------------------------

async def test_half_open_success_closes_circuit():
    cb = CircuitBreaker(fast_config(failure_threshold=2, success_threshold=1, timeout=0.0))
    await open_the_circuit(cb)
    # timeout=0 => next call transitions OPEN -> HALF_OPEN, succeeds -> CLOSED.
    assert await cb.call(ok, "back") == "back"
    assert cb.state == CircuitState.CLOSED


async def test_half_open_failure_reopens():
    cb = CircuitBreaker(fast_config(failure_threshold=2, timeout=0.0))
    await open_the_circuit(cb)
    with pytest.raises((RetryableError, CircuitOpenError)):
        await cb.call(always_raise(RetryableError("still broken")))
    assert cb.state == CircuitState.OPEN


async def test_half_open_probe_gets_single_attempt():
    """A half-open probe must not run the retry loop."""
    cb = CircuitBreaker(fast_config(failure_threshold=2, max_attempts=5, timeout=0.0))
    await open_the_circuit(cb)

    fn = fail_then_succeed(RetryableError("still flaky"), fail_times=1)
    # As a probe this gets ONE attempt: it fails, reopens, and does NOT retry
    # into the succeeding path.
    with pytest.raises((RetryableError, CircuitOpenError)):
        await cb.call(fn)
    assert cb.state == CircuitState.OPEN


# --- retry / backoff -------------------------------------------------------

async def test_fatal_error_not_retried():
    cb = CircuitBreaker(fast_config(max_attempts=3, failure_threshold=10, timeout=60.0))
    with pytest.raises(FatalError):
        await cb.call(always_raise(FatalError("nope")))
    assert cb.stats.retried_calls == 0


async def test_backoff_delay_is_positive_and_bounded():
    cb = CircuitBreaker(fast_config(base_delay=0.1, max_delay=1.0, jitter_factor=0.1))
    for retry_index in range(1, 6):
        delay = cb._calculate_backoff_delay(retry_index)
        assert delay >= 0.0
        assert delay <= 1.0 * (1 + 0.1) + 1e-9


# --- error classification --------------------------------------------------

@pytest.mark.parametrize("code,expected", [
    (429, ErrorType.RETRYABLE),
    (503, ErrorType.RETRYABLE),
    (500, ErrorType.RETRYABLE),
    (401, ErrorType.FATAL),
    (403, ErrorType.FATAL),
    (404, ErrorType.FATAL),
])
def test_classifier_status_codes(code, expected):
    err = type("E", (Exception,), {"status_code": code})()
    assert ErrorClassifier().classify(err) == expected


def test_classifier_timeout_is_retryable():
    assert ErrorClassifier().classify(asyncio.TimeoutError()) == ErrorType.RETRYABLE


def test_classifier_rate_limit_message_is_retryable():
    assert ErrorClassifier().classify(Exception("Rate limit exceeded")) == ErrorType.RETRYABLE


def test_classifier_unknown_default():
    assert ErrorClassifier().classify(Exception("something weird")) == ErrorType.UNKNOWN


def test_openai_classifier_specifics():
    from llm_circuit_breaker import OpenAIErrorClassifier
    c = OpenAIErrorClassifier()
    assert c.classify(Exception("engine_overloaded")) == ErrorType.RETRYABLE
    assert c.classify(Exception("invalid_api_key")) == ErrorType.FATAL
    assert c.classify(Exception("websocket closed unexpectedly")) == ErrorType.RETRYABLE


# --- callback safety (bug #3) ----------------------------------------------

async def test_raising_on_attempt_callback_does_not_corrupt_state():
    def boom(*_):
        raise ValueError("callback blew up")

    cb = CircuitBreaker(fast_config(on_attempt=boom, timeout=60.0))
    # A successful call whose on_attempt raises must still count as a success.
    assert await cb.call(ok) == "ok"
    assert cb.state == CircuitState.CLOSED
    assert cb.stats.successful_calls == 1
    assert cb.stats.failed_calls == 0


async def test_raising_on_state_change_callback_does_not_break_transition():
    def boom(*_):
        raise ValueError("callback blew up")

    cb = CircuitBreaker(fast_config(failure_threshold=2, on_state_change=boom, timeout=60.0))
    for _ in range(2):
        with pytest.raises(RetryableError):
            await cb.call(always_raise(RetryableError("boom")))
    # The transition still happened despite the raising callback.
    assert cb.state == CircuitState.OPEN


# --- monitoring / lifecycle ------------------------------------------------

async def test_get_stats_shape():
    cb = CircuitBreaker(fast_config(timeout=60.0))
    await cb.call(ok)
    stats = cb.get_stats()
    assert stats["state"] == "closed"
    assert stats["total_calls"] == 1
    assert stats["success_rate"] == 1.0
    assert "consecutive_failures" in stats


async def test_reset_returns_to_closed():
    cb = CircuitBreaker(fast_config(failure_threshold=2, timeout=60.0))
    await open_the_circuit(cb)
    await cb.reset()
    assert cb.state == CircuitState.CLOSED
    assert cb.stats.consecutive_failures == 0


# --- registry --------------------------------------------------------------

def test_registry_returns_same_instance():
    reset_all_breakers()
    a = get_circuit_breaker("svc")
    b = get_circuit_breaker("svc")
    assert a is b
    reset_all_breakers()
    c = get_circuit_breaker("svc")
    assert c is not a


# --- chaos monkey ----------------------------------------------------------

def test_chaos_monkey_injects_when_enabled():
    chaos = ChaosMonkey(failure_rate=1.0, error_type=ErrorType.RETRYABLE)
    chaos.enabled = True
    with pytest.raises(Exception):
        chaos.maybe_fail()


def test_chaos_monkey_silent_when_disabled():
    chaos = ChaosMonkey(failure_rate=1.0)
    chaos.enabled = False
    assert chaos.maybe_fail() is None


# --- concurrency: retry must stop if ANOTHER task opens the breaker ---------

async def test_concurrent_retry_stops_when_other_task_opens_breaker():
    """
    Task A schedules a retry; while it's backing off, task B trips the breaker
    OPEN. Task A must NOT make its second (succeeding) attempt.
    """
    cb = CircuitBreaker(fast_config(
        failure_threshold=2, max_attempts=3, base_delay=0.2, max_delay=1.0, timeout=60.0
    ))

    a_calls = {"n": 0}

    async def a_fail_then_ok():
        a_calls["n"] += 1
        if a_calls["n"] == 1:
            raise RetryableError("A transient")
        return "A late success"

    async def run_a():
        with pytest.raises(CircuitOpenError):
            await cb.call(a_fail_then_ok)

    task_a = asyncio.create_task(run_a())
    await asyncio.sleep(0.05)  # let A make attempt 1 and enter backoff
    # B fails once -> consecutive_failures now 2 (A's 1 + B's 1) -> OPEN
    with pytest.raises((RetryableError, CircuitOpenError)):
        await cb.call(always_raise(RetryableError("B transient")))
    assert cb.state == CircuitState.OPEN

    await task_a
    assert a_calls["n"] == 1  # A's 2nd (succeeding) attempt never ran
    assert cb.stats.successful_calls == 0


# --- concurrency: a stale half-open probe must not close a newer epoch ------

async def test_stale_half_open_probe_is_ignored():
    """
    A success recorded against a superseded half-open generation must not count
    toward closing the current generation.
    """
    cb = CircuitBreaker(fast_config(failure_threshold=1, success_threshold=2, timeout=0.0))
    # Open, then enter HALF_OPEN (generation bumps to 1) via a probe failure that
    # reopens, then HALF_OPEN again (generation 2).
    with pytest.raises((RetryableError, CircuitOpenError)):
        await cb.call(always_raise(RetryableError("boom")))
    assert cb.state == CircuitState.OPEN
    current_gen = cb._half_open_generation

    # Simulate a slow probe from an OLD generation completing now.
    await cb._record_success(1.0, None, half_open_generation=current_gen - 1)
    # It must not have advanced recovery of the current epoch.
    assert cb.stats.consecutive_successes == 0
    assert cb.state == CircuitState.OPEN


# --- concurrency: half-open admission limit ---------------------------------

async def test_half_open_admission_limit():
    cb = CircuitBreaker(fast_config(
        failure_threshold=1, success_threshold=5, half_open_max_calls=1, timeout=0.0
    ))
    with pytest.raises((RetryableError, CircuitOpenError)):
        await cb.call(always_raise(RetryableError("boom")))

    release = asyncio.Event()

    async def slow_probe():
        await release.wait()
        return "probe ok"

    # First probe transitions OPEN -> HALF_OPEN and holds the single slot.
    task1 = asyncio.create_task(cb.call(slow_probe))
    await asyncio.sleep(0.02)
    assert cb.state == CircuitState.HALF_OPEN

    # Second concurrent probe is rejected: admission limit is 1.
    with pytest.raises(CircuitOpenError):
        await cb.call(slow_probe)

    release.set()
    assert await task1 == "probe ok"


# --- concurrency: stale probe completion must not corrupt admission ---------

async def test_stale_probe_completion_does_not_corrupt_admission():
    """
    A slow probe from a superseded half-open epoch completing later must NOT
    free up an admission slot in the current epoch (which would let an extra
    probe past the half_open_max_calls limit).
    """
    cb = CircuitBreaker(fast_config(
        failure_threshold=1, success_threshold=10, half_open_max_calls=2, timeout=0.0
    ))
    with pytest.raises((RetryableError, CircuitOpenError)):
        await cb.call(always_raise(RetryableError("boom")))

    gen1_release = asyncio.Event()

    async def gen1_probe():
        await gen1_release.wait()
        return "gen1 ok"

    # Admit a gen-1 probe (OPEN -> HALF_OPEN); it holds a slot while it waits.
    task_gen1 = asyncio.create_task(cb.call(gen1_probe))
    await asyncio.sleep(0.02)
    assert cb.state == CircuitState.HALF_OPEN
    gen1 = cb._half_open_generation

    # A gen-1 failure reopens the breaker.
    with pytest.raises((RetryableError, CircuitOpenError)):
        await cb.call(always_raise(RetryableError("still bad")))
    assert cb.state == CircuitState.OPEN

    # Enter a NEW half-open epoch (gen 2) and fill both slots with slow probes.
    gen2_release = asyncio.Event()

    async def gen2_probe():
        await gen2_release.wait()
        return "gen2 ok"

    task_new1 = asyncio.create_task(cb.call(gen2_probe))
    await asyncio.sleep(0.02)
    assert cb.state == CircuitState.HALF_OPEN
    assert cb._half_open_generation == gen1 + 1
    task_new2 = asyncio.create_task(cb.call(gen2_probe))
    await asyncio.sleep(0.02)
    assert cb._half_open_calls == 2  # both slots taken

    # Release the STALE gen-1 probe — it must not free a gen-2 slot.
    gen1_release.set()
    await task_gen1
    await asyncio.sleep(0.02)
    assert cb._half_open_calls == 2

    # A third gen-2 probe is still rejected (limit intact).
    with pytest.raises(CircuitOpenError):
        await cb.call(gen2_probe)

    gen2_release.set()
    await asyncio.gather(task_new1, task_new2)


# --- callbacks fire outside the lock ----------------------------------------

async def test_state_change_callback_fires_outside_lock():
    seen = {"locked_during_cb": None}

    def on_change(name, old, new):
        seen["locked_during_cb"] = cb._state_lock.locked()

    cb = CircuitBreaker(fast_config(failure_threshold=1, on_state_change=on_change, timeout=60.0))
    with pytest.raises(RetryableError):
        await cb.call(always_raise(RetryableError("boom")))
    assert seen["locked_during_cb"] is False


# --- config validation ------------------------------------------------------

@pytest.mark.parametrize("kwargs", [
    {"failure_threshold": 0},
    {"success_threshold": 0},
    {"half_open_max_calls": 0},
    {"max_attempts": 0},
    {"timeout": -1.0},
])
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ValueError):
        CircuitBreakerConfig(**kwargs)
