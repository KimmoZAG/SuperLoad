"""Eager TP2 only. Inspect live logical cache rows just before token three."""

import hashlib
import json
import os
from pathlib import Path

import torch

from macro.qwen35_attention_worker import AttentionWorker
from macro.qwen35_cache_results import live_pages


def raw(x):
    return x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


def digest(x):
    return hashlib.sha256(raw(x)).hexdigest()


def logical(cache, pages, length):
    # A physical block ID is not a token position. Never include tail padding.
    ids = torch.tensor(pages, dtype=torch.long, device=cache.device)
    rows = cache.index_select(0, ids).flatten(0, 1)
    return digest(rows[:length])


class CacheWorker(AttentionWorker):
    def load_model(self):
        super().load_model()
        base = Path(os.environ["SUPERLOAD_PROBE_PATH"])
        self.cache_log = base.with_suffix(f".cache{self.rank}.jsonl").open("x", buffering=1)
        self.history = {}
        for name, block in self.model_runner.get_model().named_modules():
            if ".layers." not in name or not name.rsplit(".", 1)[-1].isdigit():
                continue
            layer = int(name.rsplit(".", 1)[-1])
            if layer % 4 != 3:
                continue
            attn = block.self_attn.attn
            attn.register_forward_pre_hook(self.observe_input(layer))
            impl = attn.impl
            # These methods follow reshape_and_cache. Never replay the cache update.
            for route, method in (("pa", "forward_paged_attention"), ("fia", "forward_fused_infer_attention")):
                fn = getattr(impl, method)
                setattr(impl, method, self.wrap(impl, layer, route, fn))

    def observe_input(self, layer):
        def hook(module, args):
            if self.event is None:
                return
            if self.step == 1:
                self.history[layer] = [hashlib.sha256() for _ in range(4)]
            for i, x in enumerate(args[1:3]):
                target = x if self.step <= 2 else x[:1]
                self.history[layer][i].update(raw(target))
                if self.step >= 3:
                    self.history[layer][2 + i].update(raw(x[1:]))
        return hook

    def wrap(self, impl, layer, route, original):
        def probe(*args, **kwargs):
            if self.event is None or self.step != 4:
                return original(*args, **kwargs)
            pos = 2 if route == "pa" else 4
            query, md, output = args[0], args[pos-1], args[pos]
            lengths = list(md.seq_lens_list)
            if (md.attn_state.name != "DecodeOnly" or query.shape[0] != 2
                    or lengths != md.seq_lens.tolist() or len(lengths) != 2
                    or getattr(impl, "enable_hamming_sparse", False)):
                raise ValueError("need dense two-row eager decode")
            key, value = impl.key_cache, impl.value_cache
            if key.ndim != 4 or key.shape != value.shape:
                raise ValueError("expected matching ND K/V caches")
            pages = live_pages(md.block_tables.tolist(), lengths, *key.shape[:2])

            def capture():
                return [logical(x, pages[i], lengths[i]) for i in range(2) for x in (key, value)]

            before = capture()
            queries = [digest(x) for x in query]
            result = original(*args, **kwargs)
            outputs = [[digest(x) for x in result]]
            for _ in range(2):
                trial = (*args[:pos], torch.empty_like(output), *args[pos+1:])
                repeated = original(*trial, **kwargs)
                outputs.append([digest(x) for x in repeated])
            if (capture() != before or [digest(x) for x in query] != queries
                    or [digest(x) for x in result] != outputs[0]
                    or live_pages(md.block_tables.tolist(), lengths, *key.shape[:2]) != pages):
                raise ValueError("attention replay changed live data")
            event = dict(wave=self.wave, rank=self.rank, layer=layer, route=route,
                         requests=self.event["requests"], lengths=lengths, query=queries,
                         layout=hashlib.sha256(json.dumps(pages).encode()).hexdigest(),
                         cache=before, source=[s.hexdigest() for s in self.history.pop(layer)],
                         outputs=outputs)
            print(json.dumps(event), file=self.cache_log)
            return result
        return probe
