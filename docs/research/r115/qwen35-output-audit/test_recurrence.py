"""Run with python -B test_recurrence.py reload.gz writeback.gz."""
import json
import sys
from pathlib import Path
from recurrence import RELOAD, WRITE, compare, load


def test(reload, write):
    a, b = load(reload, RELOAD), load(write, WRITE)
    x = compare(a, b)
    assert json.loads(Path(__file__).with_name("recurrence.json").read_bytes()) == json.loads(json.dumps(x))
    assert x["confirm_outside_old_controls"] == [143, 153, 156]
    assert x["verify_recurrent_noncontrol"] == [156, 163, 164, 168]
    assert x["verify_discordant_controls"] == [140]
    cases = x["cases"]
    assert len({(r["record"], r["epoch"]) for r in cases}) == 25
    assert all(r["record"] not in r["old_reads"] for r in cases
               if r["confirm_equal"] or r["verify_equal"])
    assert sum(r["confirm_equal"] is None for r in cases) == 15
    assert sum(bool(r["confirm_equal"]) and not r["in_old_controls"] for r in cases) == 5
    assert sum(r["verify_equal"] and not r["in_old_controls"] for r in cases) == 8
    assert [i for i,r in x["serial_intersection"].items() if not r["same_controls"]] == [143]
    assert not x["serial_intersection"][150]["serial_matches_any_size"]
    for obj, key, val, error in [
        (a["confirm"]["workers"][0][0], "verified", False, "unverified read"),
        (a["confirm"]["rows"][0]["requests"][0], "sha256", "0"*64, "input drift"),
        (a["confirm"]["workers"][1][0], "bytes", 0, "rank disagreement")]:
        old = obj[key]
        obj[key] = val
        try:
            compare(a, b)
        except ValueError as exc:
            assert str(exc) == error
        else:
            raise AssertionError(error)
        finally:
            obj[key] = old
    print("Replay, case counts, serial contrast and three rejection tests passed.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    test(*map(Path, sys.argv[1:]))
