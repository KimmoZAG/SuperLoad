"""Per-length feedback for measured TP2 reload service times."""

from math import isfinite


class ServiceFeedback:
    def __init__(self, options, profile, clock):
        if not isinstance(options, dict) or set(options) != {"alpha", "ttl_s"}:
            raise ValueError("reload_feedback requires alpha and ttl_s")
        alpha, ttl = options["alpha"], options["ttl_s"]
        if (type(alpha) not in (int, float) or not 0 < alpha <= 1
                or type(ttl) not in (int, float) or not 0 < ttl <= 86400):
            raise ValueError("expected 0 < alpha <= 1 and 0 < ttl_s <= 86400")
        self.alpha = alpha
        self.ttl_ns = ttl * 1e9
        self.profile = profile
        self.clock = clock
        self.estimates = {}
        self.candidate = None
        self.samples = {}

    def service(self, tokens):
        baseline = self.profile[tokens][1]
        if tokens in self.estimates:
            updated, value = self.estimates[tokens]
            if self.clock() - updated < self.ttl_ns:
                return value
            del self.estimates[tokens]
        return baseline

    def reserve(self, request_id, tokens, busy):
        # A second outstanding load can bias both measurements. Keep at
        # most one candidate, even if many request IDs are in flight.
        self.candidate = None
        self.samples.clear()
        if not busy and tokens in self.profile:
            self.candidate = (request_id, tokens)

    def collect(self, samples):
        for request_id, rank, tokens, ready_ms in samples:
            if self.candidate is None or request_id != self.candidate[0]:
                continue
            if (tokens != self.candidate[1] or type(rank) is not int or rank not in (0, 1)
                    or rank in self.samples or type(ready_ms) not in (float, int)
                    or ready_ms <= 0 or not isfinite(ready_ms)):
                self.candidate = None
                self.samples.clear()
                return
            self.samples[rank] = ready_ms

    def complete(self, request_id):
        if self.candidate is None or self.candidate[0] != request_id:
            return
        _, tokens = self.candidate
        self.candidate = None
        samples, self.samples = self.samples, {}
        if len(samples) != 2:
            return
        old = self.service(tokens)
        baseline = self.profile[tokens][1]
        bounded = min(2 * baseline, max(0.5 * baseline, max(samples.values())))
        updated = old + self.alpha * (bounded - old)
        if isfinite(updated) and updated > 0:
            self.estimates[tokens] = self.clock(), updated
