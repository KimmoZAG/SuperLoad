"""Extract measurements.zip and rerun the two offline audits without accelerator hardware."""

import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
JOBS = (("contention", []), ("full-hbm", ["--full-readback"]))


def main():
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        with ZipFile(HERE / "measurements.zip") as archive:
            archive.extractall(work)
        failed = 0
        for folder, extra in JOBS:
            command = [sys.executable, "-m", "micro.contention.compare", "audit",
                       "--work", str(work / folder), "--published-methods", *extra]
            print("$", " ".join(command[1:]))
            failed += subprocess.call(command, cwd=ROOT) != 0
    print(f"OK {HERE.name}: {len(JOBS) - failed}/{len(JOBS)} audits passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
