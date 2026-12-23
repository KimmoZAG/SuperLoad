"""Test-only harness for one local server. No untrusted or concurrent clients."""

import json
from pathlib import Path

from macro.qwen35_pressure import ARMS, CAPACITY, options, translate
from superload.integrations.dispatch import ReloadOrder
from superload.integrations.dynamic import DynamicConfig, DynamicIndex
from superload.integrations.hybrid_scheduler import SuperLoadHybridScheduler
from superload.integrations.reload_cost import QueuedReloadBudget, ReloadBudget, ReloadCosts


class Partition(DynamicIndex):
    def __init__(self, config, name):
        super().__init__(config)
        self.name = name

    def publish(self, ranks, entries):
        local = tuple(translate(e, self.name, inverse=True) for e in entries)
        super().publish(ranks, local)


class PressureScheduler(SuperLoadHybridScheduler):
    def configurations(self):
        return {name: options(name) for name in ARMS}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        c = self.connector
        if (c.mode != "dynamic" or c.prefix_reuse or c.options.get("host_cache_mib")
                or c.dynamic.async_pages or not c.dynamic.writable or c.dynamic.manifest.exists()
                or c.dynamic.capacity != CAPACITY * len(ARMS)):
            raise ValueError("pressure replay requires a fresh, synchronous, partitioned store")
        self.selector = Path(c.options["stats_path"]).with_suffix(".arm")
        self.trace = self.selector.with_suffix(".steps.jsonl").open("x", encoding="utf-8", buffering=1)
        self.initial = c.index
        self.arms = {}
        self.selected = None
        self.orders = {}
        for name, overrides in self.configurations().items():
            folder = c.dynamic.root / name
            folder.mkdir()
            params = {**c.options, **overrides, "path": folder}
            cfg = DynamicConfig(params, c.identity)
            costs = ReloadCosts.parse(params, "dynamic")
            budget = (QueuedReloadBudget(costs, params["reload_max_pending_mib"])
                      if params["reload_policy"] == "queued_cost" else ReloadBudget(costs))
            self.arms[name] = (cfg, Partition(cfg, name), budget)
            self.orders[name] = ReloadOrder(params, "dynamic", costs)

    def add_request(self, request):
        name = self.selector.read_text(encoding="utf-8").strip()
        c = self.connector
        if name != self.selected:
            if (self.requests or c.pending or c.index.pending or c.write_candidates
                    or c.budget.pages or (c.index.pool and c.index.pool.readers)):
                raise RuntimeError("policy switch requires a drained engine")
            c.dynamic, c.index, c.budget = self.arms[name]
            c.reload_order = self.orders[name]
            self.selected = name
        return super().add_request(request)

    def _build_kv_connector_meta(self, connector, scheduler_output):
        meta = super()._build_kv_connector_meta(connector, scheduler_output)
        if meta.transfers or meta.saves:
            meta.transfers = [translate(t, self.selected) for t in meta.transfers]
            meta.saves = [translate(t, self.selected) for t in meta.saves]
            print(json.dumps(dict(arm=self.selected, reads=[t.request_id for t in meta.transfers],
                                  writes=[t.request_id for t in meta.saves])), file=self.trace)
        return meta

    def shutdown(self):
        try:
            super().shutdown()
        finally:
            for _, index, _ in self.arms.values():
                index.close()
            self.initial.close()
            self.trace.close()


class ValueScheduler(PressureScheduler):
    def configurations(self):
        from macro.qwen35_value import SLOTS, settings

        profile = json.loads(self.selector.with_suffix(".profile.json").read_bytes())
        return {key: settings(key, profile) for key in SLOTS}
