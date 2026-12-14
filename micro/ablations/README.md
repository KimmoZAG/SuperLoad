# Prefix KV reload scheduling ablations

The [parity-cache ablation](parity_cache.py) compares the XOR cache with direct caching of either original page and with no cache. Run `python -m micro.ablations.parity_cache --help` for its options.

The [cross-page NZ prefix reuse breakdown](../../macro/results/nz-prefix-reuse-2026-12-14/README.md) compares whole-page reload, HBM prefix reuse, and in-flight staging reuse under matched donor conditions. It also includes an isolated whole-page control.

The historical [native NZ page fallback ablation](results/nz-hybrid-2026-12-08/README.md) measures first-stripe repair on 64 public-workload request pairs. Whole pages retain the native NZ transfer path. The result archive includes the replay plans and paired measurements.

The read and copy priority experiments compare two policies on the same Ascend 910B2 using identical request pairs within each condition. The read experiment changes which request gets the next read. The copy experiment starts with size-priority reads and changes which ready chunk gets the next host-to-device (H2D) copy. Reload latency is measured from the request's scheduled arrival until its last required H2D copy completes.

The six-method reference covers the same five request plans. For read priority, each plan has a reference in Buffered I/O and Direct I/O at both arrival gaps. For copy priority, use the 25 ms window from the three Mooncake Tool & Agent profiles and the Buffered I/O window from Bailian To-C. The six-method runs use each loader's own configuration. The paired ablation runs hold the other settings fixed to measure the effect of one dispatch rule. [Mooncake Tool & Agent references](../workloads/comparison.md) · [Four public-workload references](../workloads/public-workloads.md)

[Project report](https://kimmozag.github.io/SuperLoad/#ablations) · [Download runners, plans and per-chunk measurements](https://github.com/KimmoZAG/SuperLoad/releases/download/results-priority-ablations-2026-12-01/superload-priority-ablations-910b2.zip)

## Read priority with round robin as the control

With both requests eligible, round robin alternates after each chunk. The size-priority policy can read two consecutive chunks for the request with fewer KV bytes to fetch. Both arms use 16 MiB chunks, one reader, a read queue of depth two, three host staging slots (96 MiB total) and FIFO copy dispatch. The five cohorts contain 64 distinct pairs in total. Each pair was replayed in both arrival orders tested (simultaneous arrivals and the larger reload arriving 25 ms earlier), in ordinary Buffered I/O and Direct I/O, for four rounds per policy. Both arms use the same physical card for each condition. The first four cohorts used device 6. All FreeInference conditions were rerun on device 2 after a workspace interruption, excluding the incomplete attempt.

| Arrival condition | P95 latency reduction, 8–32 MiB | P95 latency change, ≥128 MiB | Pair throughput change |
| --- | ---: | ---: | ---: |
| Simultaneous | 18.6% to 48.5% | −1.9% to +6.0% | −0.69% to +0.45% |
| Larger reload 25 ms earlier | 16.3% to 30.1% | −2.9% to +14.5% | −1.50% to +0.95% |

Each range spans five cohorts and two I/O modes. Each P95 is the median of four round-level nearest-rank P95s. At 5–16 pairs per cohort, a round-level P95 equals that round's maximum. The paired bootstrap intervals for the smaller-reload improvement include zero in the two Bailian To-B conditions with a 25 ms gap. The largest increase in larger-reload P95 occurred for FreeInference, Direct I/O, at that gap. [Condition-level results and intervals](read-priority/conditions.csv) · [Results by number of chunks](read-priority/by-small-size.csv) · [Figure](read-priority/read-priority.pdf)

## Copy priority with read priority held fixed

The two arms share SuperLoad's read policy, adaptive chunk sizes and buffer configuration. At each copy dispatch, the FIFO arm selects the oldest ready chunk. The priority arm can select a ready chunk of the smaller reload ahead of the FIFO head. Both use the same timestamp instrumentation. Each row comprises 16 pairs, four rounds per pair and two policies, with the larger reload arriving 25 ms earlier.

| Workload and I/O | Runs that changed dispatch order in the priority arm | Paired gain in smaller-reload completion time, ms (95% interval) |
| --- | ---: | ---: |
| Mooncake Tool & Agent, Direct I/O | 0/64 | −0.141 (−1.234, 3.812) |
| Mooncake Tool & Agent, Buffered I/O | 0/64 | +0.051 (−0.108, 0.456) |
| Mooncake Tool & Agent, Buffered I/O with pinned memory | 3/64 | +0.109 (−0.230, 0.390) |
| Bailian To-C, Buffered I/O | 0/64 | +0.018 (−0.185, 0.195) |

A positive gain means the last KV chunk reached the accelerator earlier. We take the median paired difference across rounds for each request pair and then the median across pairs. In the Bailian condition of the published 87.2% full-loader comparison, FIFO copy dispatch took a median of 0.023 ms from queue insertion. Changing the copy policy produced no overtakes in that condition. [Mooncake event summaries](copy-priority/measured/summary.json) · [Bailian event summary](copy-priority/bailian-job/measured/summary.json)

## Arrival-driven chunk sizes

The [chunk-size ablation](progressive_chunks.py) compares fixed 2-page chunks, fixed 8-page chunks, and the current 8→4→2 policy for large reloads. All three arms use SuperLoad read and H2D priorities, the same small-reload chunk size and staging capacity, and Direct I/O with the host KV page cache disabled. The synthetic workload issues a 180 MiB reload by itself, with one small request after 25 ms, or with five small requests staggered across 90 ms. The runner verifies HBM contents in warmup and records measured arrival times, dispatched large chunk sizes, storage read calls, and time from submission to HBM readiness. [Ascend 910B2 results and raw measurements](results/progressive-chunks-2026-12-07/README.md)

Run on an idle Ascend host with CANN loaded and a new output directory on the target filesystem.

```sh
python -m micro.ablations.progressive_chunks --output /path/to/storage/new-run
```

## Recompute from the measured events

Extract the release ZIP and run these commands from its root. They read the 2,048 read-policy runs and the 512 copy-policy runs without requiring accelerator hardware. The archive also includes the individual replay plans, per-condition settings, paired effects and the FreeInference rerun manifest.

```sh
python -m pip install numpy matplotlib
python read-priority/summarize.py read-priority
python read-priority/plot.py read-priority
python copy-priority/summarize.py copy-priority/measured
python copy-priority/summarize.py copy-priority/bailian-job/measured
```

## Replay on hardware

Use Linux with CANN, access to an idle Ascend 910B2 and storage supporting Direct I/O. The original ordinary Buffered I/O profile uses NUMA node 2. Start in the extracted archive with the CANN environment loaded. Set `repo` to a local clone containing the measurement commit. Each patch applies independently to that commit.

```sh
bundle=$PWD
repo=/path/to/SuperLoad
base=0db12071d6bb7cf1813db1c8a8542e1f20feb6a6
work=$(mktemp -d)
for experiment in read-priority copy-priority; do
    mkdir "$work/$experiment"
    git -C "$repo" archive "$base" superload | tar -x -C "$work/$experiment"
    cp "$bundle/$experiment/run.py" "$bundle/start_if_idle.py" "$work/$experiment/"
done
(cd "$work/read-priority" && patch -p1 < "$bundle/read-priority/read-policy.patch")
(cd "$work/copy-priority" && patch -p1 < "$bundle/copy-priority/timing-and-policy.patch")
cp -r "$bundle/read-priority/plans" "$work/read-priority/"
cp "$bundle/copy-priority/plan.json" "$work/copy-priority/"
```

Generate the deterministic page-first corpus on the storage being tested, with enough space for 864 pages of 8 MiB. Check server processes and NPU occupancy before each replay. Run one experiment at a time. The launcher checks both again immediately before starting.

```sh
corpus=/path/to/storage/new-corpus
cd "$work/read-priority"
python - "$corpus" <<'PY'
from pathlib import Path
import sys
from superload.benchmark.prefix import CORPUS_SEED
from superload.dataset.corpus import generate
from superload.dataset.prefix import GEOMETRY
generate(Path(sys.argv[1]), GEOMETRY, CORPUS_SEED, page_count=864, layouts=("page-first",))
PY
python start_if_idle.py "$corpus" results
cd "$work/copy-priority"
python start_if_idle.py "$corpus" mooncake-results
python start_if_idle.py "$corpus" bailian-results --bailian-plan "$bundle/read-priority/plans/qwen-to-c.json"
```
