"""Online page-first backup directory for Strata's external KV tier."""

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from .strata_cache import FilePage


@dataclass(frozen=True)
class Backup:
    file: Path
    keys: tuple[bytes, ...]
    blocks: tuple[int, ...]
    host_path: str | None = None
    host_slots: tuple[int, ...] = ()
    host_hits: tuple[bool, ...] = ()


class StrataStore:
    def __init__(self, root, capacity, policy, threshold, *, max_pending):
        if min(capacity, threshold, max_pending) < 1 or policy not in ("write_back", "write_through", "write_through_selective"):
            raise ValueError("invalid Strata storage capacity or backup policy")
        self._directory = TemporaryDirectory(prefix="strata-", dir=root)
        self.capacity = capacity
        self.policy = policy
        self.threshold = threshold
        self.max_pending = min(max_pending, capacity)
        self.accesses = OrderedDict()
        self.files = OrderedDict()
        self.pages = {}
        self.pending = {}
        self.reserved = set()
        self.retired = set()

    def observe(self, keys):
        for key in keys:
            self.accesses[key] = min(self.threshold, self.accesses.get(key, 0) + 1)
            self.accesses.move_to_end(key)
        while len(self.accesses) > 4 * self.capacity:
            self.accesses.popitem(last=False)

    def locate(self, key):
        page = self.pages.get(key)
        if page is not None:
            self.files.move_to_end(page.path)
        return page

    def backup(self, keys, blocks, *, eviction=False):
        if self.policy == "write_back" and not eviction:
            return None
        pairs = [(key, block) for key, block in zip(keys, blocks)
                 if key not in self.pages and key not in self.reserved
                 and (self.policy != "write_through_selective" or self.accesses.get(key, 0) >= self.threshold)]
        limit = self.max_pending - len(self.reserved)
        if not pairs or limit <= 0:
            return None
        keys, blocks = map(tuple, zip(*pairs[:limit]))
        file = Path(self._directory.name) / (uuid4().hex + ".bin")
        backup = Backup(file, keys, blocks)
        return backup

    def submit(self, backup):
        self.pending[backup.file] = backup
        self.reserved.update(backup.keys)

    def poll(self, referenced_paths):
        settled = []
        for path, backup in tuple(self.pending.items()):
            failed = path.with_suffix(".failed")
            if not path.exists() and not failed.exists():
                continue
            self.pending.pop(path)
            self.reserved.difference_update(backup.keys)
            if failed.exists():
                failed.unlink()
                settled.append((backup, False))
                continue
            settled.append((backup, True))
            self.files[path] = backup.keys
            for index, key in enumerate(backup.keys):
                self.pages[key] = FilePage(key, path, index)
        while len(self.pages) > self.capacity:
            path, keys = self.files.popitem(last=False)
            for key in keys:
                self.pages.pop(key)
            self.retired.add(path)
        for path in self.retired - referenced_paths:
            path.unlink(missing_ok=True)
        self.retired.intersection_update(referenced_paths)
        return settled

    def close(self):
        self._directory.cleanup()
