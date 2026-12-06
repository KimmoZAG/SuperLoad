"""Local Libra policy shared by the serving and component tests."""

from collections import defaultdict, deque
from math import isfinite


IMPLEMENTATION = "libra-mixed-batches"
RELOAD_BUFFERS = 2
DEFAULT_TBT_MS = 100
INITIAL_PREFILL_TOKENS = 128
PROFILE_WINDOW = 16


class BatchBudget:
    """Select prefill tokens after reserving one token for each active decode."""

    def __init__(self, target_ms=DEFAULT_TBT_MS):
        if not isfinite(target_ms) or target_ms <= 0:
            raise ValueError("Libra needs a positive, finite TBT target")
        self.target_ms = target_ms
        self._latencies = defaultdict(lambda: deque(maxlen=PROFILE_WINDOW))

    @staticmethod
    def _shape(contexts):
        # Group similar context lengths so consecutive decode steps share observations.
        return len(contexts), ((sum(contexts) - 1) // len(contexts)) // 256

    def prefill_tokens(self, contexts, capacity):
        if not contexts or capacity <= 0:
            return max(0, capacity)
        samples = {}
        for tokens, elapsed in self._latencies.get(self._shape(contexts), ()):
            samples[tokens] = (samples.get(tokens, elapsed) + elapsed) / 2
        over = min((tokens for tokens, elapsed in samples.items() if elapsed > self.target_ms), default=None)
        fit = max((tokens for tokens, elapsed in samples.items()
                   if elapsed <= self.target_ms and (over is None or tokens < over)), default=0)
        if over is not None:
            # Probe within the known range. If decode alone misses the target, reserve the batch for it.
            budget = (fit + over) // 2
        elif fit and samples[fit] >= 0.8 * self.target_ms:
            budget = fit
        else:
            budget = max(INITIAL_PREFILL_TOKENS, 2 * fit)
        return min(capacity, budget)

    def observe(self, contexts, prefill_tokens, elapsed_ms):
        if contexts:
            self._latencies[self._shape(contexts)].append((prefill_tokens, elapsed_ms))
