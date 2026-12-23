"""Compare anonymous TP2 prefix snapshots across separately created stores."""

import argparse
import hashlib
import json
from pathlib import Path

from superload.integrations.dynamic import BLOCK, payload_bytes
from superload.integrations.hybrid import PAGE


def hashes(folder, entry, rank):
    path = folder / f"dynamic-rank{rank}.json"
    planes = json.loads(path.read_bytes())["layout"]["planes"]
    digests = [hashlib.sha256(), hashlib.sha256()]
    offset = entry["first_page"] * PAGE
    with path.with_suffix(".bin").open("rb") as source:
        source.seek(offset)
        for _, _, state, _, _, size in planes:
            length = size if state else size // BLOCK * entry["tokens"]
            data = source.read(length)
            if len(data) != length:
                raise ValueError("short snapshot")
            digests[int(state)].update(data)
        if source.tell() - offset != payload_bytes(entry["tokens"]):
            raise ValueError("incorrect snapshot geometry")
    return [digest.hexdigest() for digest in digests]


def scan(directory):
    result = {}
    for name in ("async", "sync", "base", "stable"):
        folder = directory / (name + "store")
        entries = json.loads((folder / "dynamic-index.json").read_bytes())["entries"]
        for entry in entries:
            if name == "async" or entry["key"] in result:
                result.setdefault(entry["key"], {})[name] = [
                    hashes(folder, entry, rank) for rank in (0, 1)
                ]
    return result


def compare(records):
    totals = {}
    for name in ("sync", "base", "stable"):
        same = [0, 0]
        for row in records.values():
            for stream in (0, 1):
                same[stream] += all(row["async"][r][stream] == row[name][r][stream] for r in (0, 1))
        totals[name] = dict(attention=same[0], gdn=same[1], total=len(records))
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = scan(args.directory)
    print(json.dumps(compare(data), indent=2))
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(data, output, sort_keys=True, indent=2)
        output.write("\n")
