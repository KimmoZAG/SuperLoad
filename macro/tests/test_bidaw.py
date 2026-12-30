import importlib.util
import sys
import unittest
from contextlib import ExitStack
from ctypes import memmove
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

from superload.hardware.device import CPU
from superload.integrations.bidaw import BidawDevice, BidawHost, page_keys
from superload.integrations.prefix_store import PrefixStore, prefix_key
from superload.schemes.bidaw import ReusePredictor, ghost_hits


class BidawTest(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))
        self.path = self.root / "kv.bin"
        self.path.write_bytes(b"AAAABBBBCCCCDDDDAAAABBBBEEEEFFFF")

    def host(self, cache=2, staging=4, *, live=False):
        host = BidawHost(4, cache, staging, "buffered", live_root=self.root if live else None)
        self.stack.callback(host.close)
        return host

    def device(self):
        device = BidawDevice(CPU(), 4)
        self.stack.callback(device.close)
        return device

    def read(self, host, job, now=20):
        host.dispatch(now)
        job.future.result(timeout=3)
        host.poll()
        self.assertTrue(job.ready_ns)

    def test_shared_host_pool_retains_reads_until_cache_pressure(self):
        host = BidawHost(4, 1, 2, "buffered", host_pool_pages=3)
        self.stack.callback(host.close)
        first = host.prepare("first", "one", 0, self.path, 0, (b"a", b"b"))
        self.read(host, first)
        first_slots = tuple(first.slots)
        host.release("first")
        hit = host.prepare("hit", "one", 1, self.path, 0, (b"a", b"b"))
        self.assertTrue(hit.ready_ns)
        self.assertEqual(tuple(host.transfer(hit).slots), first_slots)

        other = host.prepare("other", "two", 2, self.path, 2, (b"c", b"d"))
        host.dispatch()
        self.assertIsNone(other.future)
        host.release("hit")
        self.read(host, other)
        self.assertEqual(host.evictions, 1)
        host.release("other")
        self.assertTrue(host.prepare("again", "two", 3, self.path, 2, (b"c", b"d")).ready_ns)

    def test_hot_request_copies_while_disk_request_is_still_reading(self):
        host, device = self.host(), self.device()
        warm = host.prepare("warm", "same", 0, self.path, 0, (b"a",))
        self.read(host, warm)
        host.release(warm.request_id)

        opened, allow_read = Event(), Event()
        prefetch = host._prefetch

        def slow(job):
            opened.set()
            if not allow_read.wait(3):
                raise TimeoutError("test did not release SSD")
            return prefetch(job)

        with patch.object(host, "_prefetch", slow):
            cold = host.prepare("cold", "other", 1, self.path, 1, (b"b", b"c"))
            host.dispatch(2)
            try:
                self.assertTrue(opened.wait(3))
                hot = host.prepare("hot", "same", 3, self.path, 4, (b"a",))
                self.assertTrue(hot.ready_ns)
                self.assertFalse(cold.ready_ns)
                with CPU().allocate(4) as dest:
                    prepared = host.transfer(hot)
                    result = device.submit(prepared, (((dest, 2), (dest + 2, 2)),)).result(3)
                    self.assertEqual(CPU.download(dest, 4), b"AAAA")
                    device.verify(prepared, iter((b"AA", b"AA")), (2, 2))
                    self.assertEqual((result.storage_bytes, result.cached_pages), (0, 1))
                host.release("hot")
            finally:
                allow_read.set()
            cold.future.result(3)
            host.poll()
            self.assertTrue(cold.ready_ns)

    def test_parallel_prefetch_keeps_cancelled_slots_until_the_read_finishes(self):
        host = BidawHost(4, 0, 2, "buffered", read_workers=256)
        self.stack.callback(host.close)
        started, release = Event(), Event()
        prefetch = host._prefetch

        def hold(job):
            if job.request_id == "slow":
                started.set()
                if not release.wait(3):
                    raise TimeoutError("test did not release SSD")
            return prefetch(job)

        with patch.object(host, "_prefetch", hold):
            slow = host.prepare("slow", "one", 0, self.path, 0, (b"a",))
            fast = host.prepare("fast", "two", 1, self.path, 1, (b"b",))
            blocked = host.prepare("blocked", "three", 2, self.path, 2, (b"c",))
            try:
                host.dispatch(3)
                self.assertTrue(started.wait(3))
                fast.future.result(3)
                host.poll()
                host.release("slow")
                host.dispatch(3)
                self.assertIsNone(blocked.future)
                self.assertNotEqual(host.transfer(fast).slots, tuple(slow.slots))
            finally:
                release.set()
            slow.future.result(3)
            host.poll()
            self.assertIsNone(host.get("slow"))
            self.read(host, blocked)

    def test_hrrn_counts_only_disk_misses_and_keeps_request_age(self):
        host = self.host()
        warm = host.prepare("warm", "first", 0, self.path, 0, (b"a", b"b"))
        self.read(host, warm)
        host.release("warm")
        partial = host.prepare("partial", "first", 10, self.path, 4, (b"a", b"b", b"e"))
        cold = host.prepare("cold", "second", 8, self.path, 2, (b"c", b"d"))
        self.read(host, partial, now=13)
        self.assertEqual(partial.misses, (2,))
        self.assertEqual(partial.read_calls, 1)
        self.assertIsNone(cold.future)
        host.release("partial")
        self.read(host, cold, now=14)

    def test_failed_prefetch_releases_the_reserved_pages(self):
        host = self.host(cache=0, staging=2)
        failed = host.prepare("failed", "session", 0, self.path, 99, (b"x", b"y"))
        host.dispatch(1)
        with self.assertRaises(EOFError):
            failed.future.result(3)
        host.poll()
        self.assertIsInstance(failed.error, EOFError)
        host.release("failed", retain=False)
        recovery = host.prepare("recovery", "session", 2, self.path, 0, (b"a", b"b"))
        self.read(host, recovery)
        self.assertEqual(host.transfer(recovery).disk_pages, 2)

    def test_answer_length_changes_eviction_and_waiting_sessions_are_protected(self):
        host = self.host()
        predictor = ReusePredictor(2, fit_every=1)
        host.predictor = predictor
        predictor.observe("example", 2)
        predictor.answered("example", 200)
        for session in ("traffic-a", "traffic-b", "traffic-a", "traffic-b"):
            predictor.observe(session, 1)
        predictor.observe("example", 2)
        predictor.fitted(ghost_hits(predictor.training_window(), 2, predictor.bucket))

        for request, page in (("keep", 0), ("evict", 1)):
            job = host.prepare(request, request, page, self.path, page, (request.encode(),))
            self.read(host, job)
            host.release(request)
        predictor.answered("keep", 2)
        predictor.answered("evict", 200)
        # A short answer has a measured, close next access in the training history.
        predictor.observe("close", 1)
        predictor.answered("close", 2)
        predictor.observe("close", 1)
        self.assertGreater(predictor.potential("keep"), predictor.potential("evict"))
        new = host.prepare("new", "new", 2, self.path, 2, (b"new",))
        self.read(host, new)
        host.release("new")
        self.assertEqual(host.evictions, 1)

        hit = host.prepare("hit", "keep", 3, self.path, 0, (b"keep",))
        self.assertFalse(hit.misses)
        predictor.answered("keep", 200)
        predictor.answered("new", 2)
        incoming = host.prepare("incoming", "incoming", 4, self.path, 3, (b"incoming",))
        self.read(host, incoming)
        host.release("incoming")
        still_hot = host.prepare("still-hot", "keep", 5, self.path, 0, (b"keep",))
        self.assertFalse(still_hot.misses)
        miss = host.prepare("miss", "evict", 5, self.path, 1, (b"evict",))
        self.assertEqual(miss.misses, (0,))

    def test_writeback_keeps_ssd_copy_and_publishes_hot_data_after_completion(self):
        host, device = self.host(cache=1, live=True), self.device()
        keys = page_keys([1, 2, 3, 4], 2, 2)
        self.assertEqual(keys, page_keys([1, 2, 3, 4, 5], 2, 2))
        transfer = host.begin_save("done", "session", 0, keys, (0, 1))
        self.assertTrue(host.saving("session"))
        self.assertEqual(host.version("session"), (None, ()))
        with CPU().allocate(8) as src:
            memmove(src, b"WXYZabcd", 8)
            device.save(transfer, (((src, 4),), ((src + 4, 4),))).result(3)
        host.finish_save("done")
        path, published = host.version("session")
        self.assertEqual((path.read_bytes(), published), (b"WXYZabcd", keys))
        job = host.prepare("followup", "session", 1, path, 0, published)
        self.assertEqual(job.misses, (1,))
        self.read(host, job)
        with CPU().allocate(8) as dest:
            result = device.submit(host.transfer(job), (((dest, 4),), ((dest + 4, 4),))).result(3)
            self.assertEqual(CPU.download(dest, 8), b"WXYZabcd")
        self.assertEqual((result.storage_bytes, result.cached_pages), (4, 1))

    def connector_config(self):
        base = ModuleType("vllm_connector_base")

        class Base:
            def __init__(self, config, role, kv_cache_config):
                self._vllm_config = config
                self._kv_transfer_config = config.kv_transfer_config

            def _get_connector_metadata(self):
                return self.metadata

        base.KVConnectorBase_V1 = Base
        base.KVConnectorMetadata = object
        base.KVConnectorRole = NS(SCHEDULER="scheduler")
        modules = {"torch": ModuleType("torch"), "torch_npu": ModuleType("torch_npu"),
                   "vllm.distributed.kv_transfer.kv_connector.v1.base": base}
        source = Path(__file__).resolve().parents[2] / "superload/integrations/vllm_ascend.py"
        spec = importlib.util.spec_from_file_location("superload.integrations._bidaw_connector_test", source)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modules | {spec.name: module}):
            spec.loader.exec_module(module)
        config = NS(parallel_config=NS(world_size=1), speculative_config=None,
                    cache_config=NS(block_size=2, cache_dtype="auto", enable_prefix_caching=False),
                    model_config=NS(model="model", revision=None, dtype="bf16"),
                    kv_transfer_config=NS(kv_connector_extra_config={
                        "path": str(self.root / "prefix"), "policy": "bidaw", "io": "buffered",
                        "buffer_pages": 2, "bidaw_cache_pages": 1}))
        return module.SuperLoadConnector, config

    def request(self, request_id, tokens):
        return NS(request_id=request_id, prompt_token_ids=tokens, mm_features=[], lora_request=None,
                  cache_salt=None, arrival_time=0, num_output_tokens=98, status=NS(name="FINISHED_STOPPED"),
                  sampling_params=NS(extra_args={"bidaw_session_id": "user"}))

    def test_connector_defers_block_allocation_and_records_the_answer(self):
        connector_type, config = self.connector_config()
        store = PrefixStore(self.root / "prefix", model="model:None:bf16:auto", block_size=2, create=True)
        store.page_bytes = 4
        tokens = [1, 2, 3]
        store.append(prefix_key(tokens, 2), 1, [b"ABCD"])
        connector = connector_type(config, "scheduler", NS(kv_cache_groups=[None]))
        self.stack.callback(connector.shutdown)
        request = self.request("test", tokens)
        connector.on_new_request(request)
        self.assertEqual(connector.get_num_new_matched_tokens(request, 0), (None, False))
        self.assertFalse(connector.build_connector_meta(None).transfers)
        connector._bidaw_host.get("test").future.result(3)
        self.assertEqual(connector.get_num_new_matched_tokens(request, 0), (2, True))
        connector.update_state_after_alloc(request, NS(get_block_ids=lambda: ([9],)), 2)
        transfer, = connector.build_connector_meta(None).transfers
        self.assertEqual((transfer.block_ids, transfer.prepared.disk_pages), ((9,), 1))
        connector.update_connector_output(NS(finished_recving={"test"}, finished_sending=None))
        self.assertEqual(connector.request_finished(request, [9]), (False, None))
        self.assertEqual(connector._bidaw_host.predictor._answers["user"], 98)

    def test_live_connector_serves_the_history_from_the_actual_output(self):
        connector_type, config = self.connector_config()
        config.kv_transfer_config.kv_connector_extra_config["bidaw_writeback"] = True
        interface = ModuleType("vllm_kv_cache_interface")
        interface.FullAttentionSpec = type("FullAttentionSpec", (NS,), {})
        attention = interface.FullAttentionSpec(block_size=2, page_size_bytes=4,
                                                sliding_window=None, attention_chunk_size=None)
        cache = NS(kv_cache_groups=[NS(kv_cache_spec=attention, layer_names=["layer"])])
        with patch.dict(sys.modules, {"vllm.v1.kv_cache_interface": interface}):
            scheduler = connector_type(config, "scheduler", cache)
            worker = connector_type(config, "worker", cache)
        self.stack.callback(scheduler.shutdown)
        worker._bidaw_device = self.device()
        previous = self.request("previous", [1])
        previous.all_token_ids = [1, 2, 3]
        previous.num_tokens = 3
        previous.num_computed_tokens = 2
        with CPU().allocate(8) as address:
            worker._planes = [(NS(data_ptr=lambda: address), 4)]
            memmove(address, b"ABCD", 4)
            self.assertEqual(scheduler.request_finished(previous, [0]), (True, None))
            current = self.request("current", [1, 2, 4])
            self.assertEqual(scheduler.get_num_new_matched_tokens(current, 0), (None, False))
            worker.metadata = scheduler.build_connector_meta(None)
            worker.start_load_kv(None)
            worker._saving["previous"].result(3)
            saved, loaded = worker.get_finished({"previous"})
            self.assertEqual(saved, {"previous"})
            scheduler.update_connector_output(NS(finished_sending=saved, finished_recving=loaded))

            self.assertEqual(scheduler.get_num_new_matched_tokens(current, 0), (2, True))
            scheduler.update_state_after_alloc(current, NS(get_block_ids=lambda: ([1],)), 2)
            worker.metadata = scheduler.build_connector_meta(None)
            worker.start_load_kv(None)
            result = worker._active["current"][0].result(3)
            self.assertEqual((result.storage_bytes, result.cached_pages), (0, 1))
            self.assertEqual(CPU.download(address + 4, 4), b"ABCD")


if __name__ == "__main__":
    unittest.main()
