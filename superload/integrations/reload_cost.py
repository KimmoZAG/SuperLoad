"""Scheduler-side admission for Qwen3.5 TP2 snapshots. Costs are per rank."""

from dataclasses import asdict, dataclass
from math import isfinite

from .dynamic import payload_bytes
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
        if policy == "always":
            if "reload_costs" in options:
                raise ValueError("reload_costs requires reload_policy=cost")
            return None
        if policy != "cost" or mode not in ("load", "dynamic"):
            raise ValueError("reload_policy=cost requires load or dynamic mode")
        try:
            return cls(**options["reload_costs"])
        except (KeyError, TypeError) as exc:
            raise ValueError("expected prefill_us_per_token, read_mib_s, overhead_ms and margin_ms") from exc

    def estimate(self, tokens, pending_pages):
        # The terminal GDN state and page padding apply even to short hits.
        pages = pages_for(payload_bytes(tokens))
        saved = tokens * self.prefill_us_per_token / 1000
        service = self.overhead_ms + pages * 1000 / self.read_mib_s
        wait = pending_pages * 1000 / self.read_mib_s
        return Estimate(tokens, pages, pending_pages, saved, service, wait, self.margin_ms,
                        saved > service + wait + self.margin_ms)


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
