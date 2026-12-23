"""Trace actual TP dispatch batches in the isolated adaptive replay."""

import json
from pathlib import Path

from superload.integrations.hybrid_scheduler import SuperLoadHybridScheduler


class AdaptiveScheduler(SuperLoadHybridScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        c = self.connector
        if c.mode != "dynamic" or c.dynamic.manifest.exists() or c.prefix_reuse:
            raise ValueError("expected a fresh trial store without local prefix reuse")
        prefix = Path(c.options["stats_path"])
        with prefix.with_suffix(".active.json").open("x", encoding="utf-8") as out:
            json.dump(c.options, out)
        self.trace = prefix.with_suffix(".steps.jsonl").open("x", encoding="utf-8", buffering=1)

    def _build_kv_connector_meta(self, connector, scheduler_output):
        meta = super()._build_kv_connector_meta(connector, scheduler_output)
        if meta.transfers or meta.saves:
            print(json.dumps(dict(reads=[t.request_id for t in meta.transfers],
                                  writes=[t.request_id for t in meta.saves])), file=self.trace)
        return meta

    def shutdown(self):
        try:
            super().shutdown()
        finally:
            self.trace.close()
