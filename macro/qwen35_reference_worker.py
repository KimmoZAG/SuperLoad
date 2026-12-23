"""Dense final-position attention reference for the two-row TP2 BF16 probe."""

import json
import os
from pathlib import Path

import torch

from macro.qwen35_cache_worker import CacheWorker, digest
from macro.qwen35_cache_results import live_pages
from macro.qwen35_results import require


def dense(query, key, value, scale):
    """Eight query heads share a single local K/V head. All live positions are causal."""
    require(query.shape == (8, 256) and key.shape == value.shape and key.shape[1:] == (1, 256)
            and scale == 1 / 16 and all(t.device.type == "cpu" for t in (query, key, value)),
            "expected the Qwen3.5 TP2 CPU reference shape")
    scores = (query.float() @ key[:, 0].float().T) * scale
    return torch.softmax(scores, dim=-1) @ value[:, 0].float()


def compare(outputs, reference):
    error = (torch.stack(outputs).float() - reference).abs()
    require(tuple(error.shape) == (3, 8, 256) and torch.isfinite(error).all().item(),
            "incomplete or nonfinite reference comparison")
    return dict(maximum=error.amax(dim=-1).tolist(), squared=error.square().sum(dim=-1).tolist())


class ReferenceWorker(CacheWorker):
    def load_model(self):
        super().load_model()
        base = Path(os.environ["SUPERLOAD_PROBE_PATH"])
        self.ref_log = base.with_suffix(f".reference{self.rank}.jsonl").open("x", buffering=1)

    def wrap(self, impl, layer, route, original):
        captured = []

        def record(*args, **kwargs):
            out = original(*args, **kwargs)
            if self.event is not None and self.step == 4:
                captured.append(out.detach().cpu().reshape(2, 8, 256).clone())
            return out

        standard = super().wrap(impl, layer, route, record)

        def probe(*args, **kwargs):
            result = standard(*args, **kwargs)
            if self.event is None or self.step != 4:
                return result
            require(route == "fia" and impl.sinks is None and impl.sliding_window is None
                    and not impl.enable_hamming_sparse and len(captured) == 3,
                    "unsupported reference path")
            query, md = args[0], args[3]
            require(md.causal and md.actual_seq_lengths_q == [1, 2] and query.dtype == torch.bfloat16,
                    "require two final-position queries")
            lengths = list(md.seq_lens_list)
            pages = live_pages(md.block_tables.tolist(), lengths, *impl.key_cache.shape[:2])
            cache, queries, errors = [], [], []
            for i in (0, 1):
                q = query[i].detach().cpu().reshape(8, 256)
                queries.append(digest(q))
                ids = torch.tensor(pages[i], device=query.device, dtype=torch.long)
                kv = [c.index_select(0, ids).flatten(0, 1)[:lengths[i]].detach().cpu()
                      for c in (impl.key_cache, impl.value_cache)]
                cache.extend(digest(x) for x in kv)
                ref = dense(q, *kv, impl.scale)
                errors.append(compare([out[i] for out in captured], ref))
            event = dict(wave=self.wave, layer=layer, rank=self.rank, lengths=lengths, query=queries,
                         cache=cache, outputs=[[digest(x) for x in out] for out in captured], errors=errors)
            captured.clear()
            print(json.dumps(event, allow_nan=False), file=self.ref_log)
            return result
        return probe
