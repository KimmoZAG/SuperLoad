import importlib.util
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from superload.integrations.completion import CompletionMailbox


WAITING = object()
STOPPED = object()


class SchedulerStub:
    def __init__(self):
        self.requests = {}
        self.finished_recving_kv_req_ids = set()
        self.output = None

    def schedule(self):
        return self.finished_recving_kv_req_ids.copy()

    def _update_from_kv_xfer_finished(self, output):
        self.output = output


@dataclass
class Completion:
    finished_recving: set
    invalid_block_ids: set


def load_scheduler():
    source = Path(__file__).resolve().parents[2] / "superload/integrations/early_vllm.py"
    spec = importlib.util.spec_from_file_location("test_early_vllm", source)
    module = importlib.util.module_from_spec(spec)
    stubs = {
        "vllm.v1.core.sched.async_scheduler": SimpleNamespace(AsyncScheduler=SchedulerStub),
        "vllm.v1.request": SimpleNamespace(RequestStatus=SimpleNamespace(WAITING_FOR_REMOTE_KVS=WAITING)),
    }
    with patch.dict("sys.modules", stubs):
        spec.loader.exec_module(module)
    return module.EarlyCompletionScheduler()


class EarlyCompletionTest(unittest.TestCase):
    def test_mailbox_matches_only_the_current_transfer(self):
        sock = Mock()
        sock.recv.side_effect = [b'["missing",null]', b'["active",1]', b'broken',
                                 b'["active",2]', b'["active",2]', BlockingIOError]
        with patch("superload.integrations.completion.socket.socket", return_value=sock), \
                patch("superload.integrations.completion.socket.AF_UNIX", 1, create=True):
            mailbox = CompletionMailbox("test", receiver=True)
            pending = {"active": 2, "other": 4}
            self.assertEqual(list(mailbox.ready(pending)), ["active"])
            self.assertEqual(pending, {"other": 4})
            mailbox.close()

    def test_late_notifications_do_not_repeat_an_early_receive(self):
        scheduler = load_scheduler()
        traced = []
        scheduler.connector = SimpleNamespace(take_early_completions=lambda: ("resumed", "aborted", "missing"),
                                              trace_early_completions=traced.append)
        scheduler.requests = {"resumed": SimpleNamespace(status=WAITING), "aborted": SimpleNamespace(status=STOPPED)}
        self.assertEqual(scheduler.schedule(), {"resumed"})
        self.assertEqual(traced, [{"resumed"}])
        output = Completion({"resumed", "aborted", "failed-disk"}, {11})
        scheduler._update_from_kv_xfer_finished(output)
        self.assertEqual(scheduler.output, Completion({"aborted", "failed-disk"}, {11}))
        self.assertEqual(output.finished_recving, {"resumed", "aborted", "failed-disk"})
        self.assertFalse(scheduler._early_reported)
