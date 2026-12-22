"""Stable submission order within an already allocated TP2 read batch."""

from .dynamic import payload_bytes
from .hybrid import pages_for


class ReloadOrder:
    def __init__(self, options, mode, costs):
        self.order = options.get("reload_order", "arrival")
        if self.order not in ("arrival", "shortest", "benefit"):
            raise ValueError("reload_order must be arrival, shortest or benefit")
        if self.order != "arrival" and mode not in ("dynamic", "load"):
            raise ValueError("reload ordering requires load or dynamic mode")
        if self.order == "benefit" and costs is None:
            raise ValueError("benefit ordering requires calibrated reload costs")
        self.costs = costs

    def _priority(self, transfer):
        # A shared full attention block eliminates 20 MiB of reads per rank.
        # Always include the terminal GDN state and final partial page.
        external = transfer.tokens - transfer.cached_tokens
        if external <= 0:
            raise ValueError("expected a nonempty external suffix")
        if self.order == "shortest":
            return pages_for(payload_bytes(external))
        quote = self.costs.estimate(external, 0)
        # Queuing is common to this batch. Compare marginal savings per ms
        # of service, without rejecting or splitting an allocated transfer.
        return -(quote.saved_ms - quote.margin_ms - quote.service_ms) / quote.service_ms

    def arrange(self, transfers):
        if self.order == "arrival" or len(transfers) < 2:
            return transfers
        return sorted(transfers, key=self._priority)
