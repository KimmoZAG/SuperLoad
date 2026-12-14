"""Recompute the checked-in workload summaries from the unchanged release ZIPs."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from superload.benchmark import COMPARISON_METHODS

from .comparison_data import read, summarize


def summarize_archive(archive, release):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != release['sha256']:
        raise ValueError('Release SHA-256 mismatch')
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        with ZipFile(archive) as source:
            for name in source.namelist():
                path = PurePosixPath(name)
                if path.is_absolute() or '..' in path.parts or '\\' in name or ':' in name:
                    raise ValueError('Unsafe archive member: ' + name)
            source.extractall(root)
        if (root / 'plan.json').exists():
            groups = {'tool-agent': root}
        else:
            groups = {name: root / name for name in (
                'mooncake-conversation', 'qwen-to-b', 'qwen-to-c', 'freeinference')}
        results = {}
        for name, folder in groups.items():
            identity = json.loads((folder / 'plan.json').read_text())['workload']
            plan, runs = read(folder, workload=identity)
            results[name] = summarize(plan, runs, include_methods=COMPARISON_METHODS)
    # Normalize integer JSON keys for direct comparison with the saved summary.
    return json.loads(json.dumps({'schema': 1, 'source_release': release, 'workloads': results}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result_dir', type=Path)
    args = parser.parse_args()
    folder = args.result_dir
    release = json.loads((folder / 'release.json').read_text(encoding='utf-8'))
    result = summarize_archive(folder / 'measurements.zip', release)
    (folder / 'summary.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
