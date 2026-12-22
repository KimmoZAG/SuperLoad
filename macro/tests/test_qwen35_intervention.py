import unittest
from types import SimpleNamespace

from macro.qwen35_intervention import MODES, mixed_prefix, replace_decode_projection
from macro.qwen35_intervention_replay import waves


class Rows:
    """Tiny tensor double with a view for [:n]. No NPU runtime in the audit."""
    ndim = 2
    dtype = "bf16"
    device = "npu"

    def __init__(self, values, limit=None):
        self.values = values
        self.shape = (len(values) if limit is None else limit, 1)

    def __getitem__(self, key):
        if key.start is not None or key.step is not None:
            raise AssertionError("expected a prefix slice")
        return Rows(self.values, min(key.stop, self.shape[0]))

    def copy_(self, source):
        self.values[:self.shape[0]] = source.values[:source.shape[0]]

    def contiguous(self):
        return self

    def clone(self):
        return Rows(self.values[:self.shape[0]])


class TestIntervention(unittest.TestCase):
    def test_projection_edits_only_decode_rows(self):
        for mode in MODES:
            for stage in ("qkvz", "expert"):
                for bias in (None, object()):
                    module = SimpleNamespace(forward=lambda x: (Rows([17, 19]), bias))
                    live = Rows([2, 3, 5, 7])
                    actual, pair = replace_decode_projection(mode, stage, 2, module, (live,), (live, bias))
                    enabled = mode in ("both", stage)
                    self.assertIs(actual[1], bias)
                    self.assertEqual(actual[0].values, [17, 19, 5, 7] if enabled else [2, 3, 5, 7])
                    self.assertEqual(live.values, [2, 3, 5, 7])
                    self.assertEqual(pair is not None, enabled)

    def test_noop_and_bad_geometry(self):
        live = Rows([9, 1])
        for n in (0, 2):
            meta = SimpleNamespace(num_decodes=n, num_prefills=int(not n))
            self.assertEqual(mixed_prefix(meta, 2), 0)
        with self.assertRaisesRegex(ValueError, "geometry"):
            replace_decode_projection("both", "expert", 1, SimpleNamespace(forward=lambda x: live),
                                      (live,), live)
        for mode in ("", "qkv"):
            with self.assertRaises(ValueError):
                replace_decode_projection(mode, "qkvz", 1, None, (), live)

    def test_layout(self):
        for cu in ([0, 1, 2, 72], [0, 3, 4, 72], [0, 1, 2, 71], [0, 1, 72]):
            meta = SimpleNamespace(num_decodes=2, num_prefills=1,
                                   non_spec_query_start_loc=SimpleNamespace(tolist=lambda: cu))
            if cu == [0, 1, 2, 72]:
                self.assertEqual(mixed_prefix(meta, 72), 2)
                meta.spec_sequence_masks = True
            with self.assertRaises(ValueError):
                mixed_prefix(meta, 72)

    def test_counterbalanced_plan(self):
        jobs = [dict(record=n) for n in (132, 140, 153)]
        steps = list(waves(jobs, None))
        self.assertEqual(len(steps), 18)
        self.assertEqual([s[2:] for s in steps[:9]], [s[2:] for s in steps[9:][::-1]])
        self.assertEqual(len({s[0] for s in steps}), 18)
