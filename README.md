# llm-circuit-breaker

An async **circuit breaker** with retry, exponential backoff + jitter, and pluggable
error classification — built for **LLM, voice, and HTTP API calls** that fail in messy,
real-world ways (429s, 5xx, timeouts, dropped WebSockets).

Extracted from a production voice-AI agent, where flaky upstream APIs needed to **fail
fast, recover cleanly, and never cascade**. Zero runtime dependencies — just `asyncio`
and the standard library.

```python
from llm_circuit_breaker import get_circuit_breaker, CircuitBreakerConfig, CircuitOpenError

breaker = get_circuit_breaker(
    "openai-chat",
    config=CircuitBreakerConfig(failure_threshold=5, timeout=30.0, max_attempts=3),
)

try:
    result = await breaker.call(client.chat.completions.create, model="gpt-4o", messages=msgs)
except CircuitOpenError:
    result = await fallback()  # circuit is open — fail fast instead of piling on
```

## Why

When you call an external API from an agent or backend, a bad minute upstream shouldn't
take *you* down. A circuit breaker watches failures and, once they cross a threshold,
**stops sending calls** for a cooldown window — then carefully tests whether the
dependency has recovered before resuming. This library adds the pieces you actually need
in production:

- **Three states** — `CLOSED` (normal), `OPEN` (fail fast), `HALF_OPEN` (probing recovery).
- **Retry with exponential backoff + jitter** — retries only *retryable* errors, with
  clamped jitter to avoid thundering-herd retries.
- **Error classification** — HTTP status codes and exception types are sorted into
  `RETRYABLE` / `FATAL` / `UNKNOWN`, so a 429 retries but a 401 fails immediately.
- **Half-open admission control** — limits concurrent trial calls while probing, so a
  half-recovered dependency doesn't get slammed.
- **Monitoring hooks** — `on_state_change` / `on_attempt` callbacks and a `get_stats()`
  snapshot (success rate, consecutive failures, open count) for metrics/alerting.
- **Per-call timeouts, correlation IDs, and a manual `record_success` / `record_failure`
  API** for streaming flows where the `call()` wrapper doesn't fit.
- **Chaos testing** — a built-in `ChaosMonkey` to inject failures and verify behavior.

## Install

```bash
pip install llm-circuit-breaker      # from PyPI (once published)
# or, from source:
pip install -e ".[dev]"
```

Requires Python 3.9+.

## State machine

```
                 failures >= failure_threshold
     ┌────────┐ ───────────────────────────────▶ ┌────────┐
     │ CLOSED │                                   │  OPEN  │
     └────────┘ ◀─────────────────────────────── └────────┘
         ▲       successes >= success_threshold        │
         │                                              │ timeout elapsed
         │            ┌───────────┐                     │
         └─────────── │ HALF_OPEN │ ◀───────────────────┘
                      └───────────┘
                   probe calls (admission-limited);
                   any failure ⇒ back to OPEN
```

## Usage

### Wrap any async callable

```python
from llm_circuit_breaker import CircuitBreaker, CircuitBreakerConfig

breaker = CircuitBreaker(CircuitBreakerConfig(
    name="tts",
    failure_threshold=5,     # open after 5 consecutive failures
    success_threshold=2,     # close after 2 successes while half-open
    half_open_max_calls=3,   # max concurrent probe calls
    timeout=60.0,            # seconds to stay open before probing
    max_attempts=3,          # total attempts per call (1 initial + 2 retries)
    base_delay=0.1,
    max_delay=30.0,
    jitter_factor=0.1,
))

audio = await breaker.call(tts_client.synthesize, text, call_timeout=10.0)
```

Retries stop early the moment a call's own failures trip the breaker — it will
not keep hammering a dependency it just decided is unhealthy. A half-open probe
gets a single attempt (no retries): it either succeeds or re-opens the circuit.

### One breaker per dependency

Use the registry so each upstream (LLM, STT, TTS, your own API) gets an isolated breaker:

```python
from llm_circuit_breaker import get_circuit_breaker

llm = get_circuit_breaker("llm")
stt = get_circuit_breaker("stt")
tts = get_circuit_breaker("tts")
```

### Custom error classification

Ship-with classifiers cover generic HTTP + an `OpenAIErrorClassifier`. Subclass to teach
the breaker about your provider's error shapes:

```python
from llm_circuit_breaker import ErrorClassifier, ErrorType

class MyProviderClassifier(ErrorClassifier):
    def classify(self, error):
        base = super().classify(error)
        if base is not ErrorType.UNKNOWN:
            return base
        if "overloaded" in str(error).lower():
            return ErrorType.RETRYABLE
        return ErrorType.UNKNOWN

breaker = CircuitBreaker(config, error_classifier=MyProviderClassifier())
```

### Observe it

```python
def on_state_change(name, old, new):
    metrics.gauge(f"circuit.{name}.state", new.value)

config = CircuitBreakerConfig(name="llm", on_state_change=on_state_change)
...
print(breaker.get_stats())
# {'name': 'llm', 'state': 'closed', 'success_rate': 0.98, 'circuit_opened_count': 1, ...}
```

## Runnable example

```bash
python examples/protect_openai_call.py
```

Simulates a flaky LLM endpoint and shows the breaker opening, failing fast, then
recovering through the half-open state.

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

Covers state transitions, retry/backoff, error classification, the registry, stats,
reset, and chaos injection.

## Caveat

Only wrap **idempotent or safely retriable** operations, or guard them with idempotency
keys. Retrying a non-idempotent call (e.g. "charge card") can cause duplicate side
effects.

## License

MIT © Emiliano Gallardo
