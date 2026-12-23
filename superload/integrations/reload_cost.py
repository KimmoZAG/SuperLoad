"""Scheduler-side admission for Qwen3.5 TP2 snapshots. Costs are per rank."""

from dataclasses import asdict, dataclass, replace
from math import isfinite
from sys import float_info
from time import monotonic_ns

from .dynamic import payload_bytes
from .feedback import ServiceFeedback
from .hybrid import pages_for


@dataclass(frozen=True)
class Estimate:
    tokens: int
    pages: int
    pending_pages: int
    saved_ms: float
    service_ms: float
    queue_ms: float
    margin_ms: float
    reload: bool


@dataclass(frozen=True)
class ReloadCosts:
    """Use marginal prefill savings, excluding the unavoidable suffix launch."""

    prefill_us_per_token: float
    read_mib_s: float
    overhead_ms: float
    margin_ms: float

    def __post_init__(self):
        for name, value in asdict(self).items():
            if (type(value) not in (int, float) or not isfinite(value) or value < 0
                    or (name in ("prefill_us_per_token", "read_mib_s") and not value)):
                raise ValueError(f"invalid reload cost: {name}")

    @classmethod
    def parse(cls, options, mode):
        policy = options.get("reload_policy", "always")
        if "reload_feedback" in options and (policy != "queued_cost" or "reload_profile" not in options):
            raise ValueError("reload_feedback requires queued_cost with reload_profile")
        if policy == "queued_cost":
            limit = options.get("reload_max_pending_mib")
            if type(limit) is not int or limit <= 0:
                raise ValueError("queued_cost requires positive integer reload_max_pending_mib")
        elif "reload_max_pending_mib" in options:
            raise ValueError("reload_max_pending_mib requires queued_cost")
        if policy == "always":
            if "reload_costs" in options or "reload_profile" in options:
                raise ValueError("reload_costs requires reload_policy=cost")
            return None
        if policy not in ("cost", "queued_cost") or mode not in ("load", "dynamic"):
            raise ValueError("cost scheduling requires load or dynamic mode")
        try:
            base = cls(**options["reload_costs"])
        except (KeyError, TypeError) as exc:
            raise ValueError("expected prefill_us_per_token, read_mib_s, overhead_ms and margin_ms") from exc
        if "reload_profile" in options:
            costs = MeasuredCosts(base, options["reload_profile"])
            if "reload_feedback" in options:
                costs.feedback = ServiceFeedback(options["reload_feedback"], costs.by_tokens, monotonic_ns)
            return costs
        return base

    def estimate(self, tokens, pending_pages):
        # The terminal GDN state and page padding apply even to short hits.
        pages = pages_for(payload_bytes(tokens))
        saved = tokens * self.prefill_us_per_token / 1000
        service = self.overhead_ms + pages * 1000 / self.read_mib_s
        wait = pending_pages * 1000 / self.read_mib_s
        return Estimate(tokens, pages, pending_pages, saved, service, wait, self.margin_ms,
                        saved > service + wait + self.margin_ms)


class MeasuredCosts:
    """Exact external lengths only. Keep the operator's fallback for other shapes."""

    def __init__(self, base, profile):
        if not isinstance(profile, dict) or not profile:
            raise ValueError("expected a nonempty reload_profile")
        self.base = base
        self.feedback = None
        self.by_tokens = {}
        for length, row in profile.items():
            if (not isinstance(length, str) or not length.isascii() or not length.isdecimal()
                    or length.startswith("0") or len(length) > 10
                    or not isinstance(row, dict) or set(row) != {"saved_ms", "service_ms"}):
                raise ValueError("expected canonical token counts and saved_ms/service_ms")
            saved, service = row["saved_ms"], row["service_ms"]
            if (any(type(v) not in (float, int) or not 0 <= v <= float_info.max for v in (saved, service))
                    or service == 0):
                raise ValueError("expected nonnegative savings and positive service time")
            self.by_tokens[int(length)] = saved, service

    def estimate(self, tokens, pending_pages):
        quote = self.base.estimate(tokens, pending_pages)
        if tokens not in self.by_tokens:
            return quote
        saved, service = self.by_tokens[tokens]
        if self.feedback is not None:
            service = self.feedback.service(tokens)
        return replace(quote, saved_ms=saved, service_ms=service,
                       reload=saved > service + quote.queue_ms + quote.margin_ms)


class ReloadBudget:
    """Only allocated requests count. Release when both workers finish receiving."""

    def __init__(self, costs):
        self.costs = costs
        self.outstanding = {}
        self.pages = 0

    def estimate(self, tokens):
        return self.costs.estimate(tokens, self.pages)

    def reserve(self, request_id, tokens):
        if request_id in self.outstanding:
            raise RuntimeError("duplicate hybrid reload reservation")
        pages = pages_for(payload_bytes(tokens))
        self.outstanding[request_id] = pages
        self.pages += pages

    def complete(self, request_ids):
        for request_id in request_ids or ():
            self.pages -= self.outstanding.pop(request_id, 0)


@dataclass(frozen=True)
class QueueEstimate(Estimate):
    limit_mib: int
    limited: bool


class QueuedReloadBudget(ReloadBudget):
    """Track estimated serial work separately from actual unacknowledged pages."""

    def __init__(self, costs, limit_mib, clock=monotonic_ns):
        super().__init__(costs)
        if type(limit_mib) is not int or limit_mib <= 0:
            raise ValueError("expected positive reload limit")
        self.limit_mib = limit_mib
        self.clock = clock
        self.last_ns = clock()
        self.remaining = {}
        self.dispatched = set()

    def _advance(self):
        now = self.clock()
        elapsed = (now - self.last_ns) / 1e6
        self.last_ns = now
        # Charge elapsed time once, never in parallel on both ranks or once
        # per request. Probes cannot age a batch that hasn't left the scheduler.
        for key, work in self.remaining.items():
            if elapsed <= 0:
                break
            if key in self.dispatched:
                consumed = min(work, elapsed)
                self.remaining[key] -= consumed
                elapsed -= consumed

    def estimate(self, tokens):
        self._advance()
        quote = super().estimate(tokens)
        wait = sum(self.remaining.values())
        limited = self.pages + quote.pages > self.limit_mib
        reload = not limited and quote.saved_ms > quote.service_ms + wait + quote.margin_ms
        return QueueEstimate(**asdict(replace(quote, queue_ms=wait, reload=reload)),
                             limit_mib=self.limit_mib, limited=limited)

    def reserve(self, request_id, tokens):
        quote = self.costs.estimate(tokens, 0)
        if self.pages + quote.pages > self.limit_mib:
            raise RuntimeError("reload would exceed the pending limit")
        super().reserve(request_id, tokens)
        if feedback := getattr(self.costs, "feedback", None):
            feedback.reserve(request_id, tokens, busy=bool(self.remaining))
        self.remaining[request_id] = quote.service_ms

    def dispatch(self, request_ids):
        self._advance()
        for key in request_ids:
            if key not in self.remaining or key in self.dispatched:
                raise RuntimeError("unknown or duplicate reload dispatch")
            self.dispatched.add(key)

    def complete(self, request_ids):
        self._advance()
        for key in request_ids or ():
            if key in self.dispatched and (feedback := getattr(self.costs, "feedback", None)):
                feedback.complete(key)
            self.remaining.pop(key, None)
            self.dispatched.discard(key)
            self.pages -= self.outstanding.pop(key, 0)
