# Offline reproduction and writeback cross-check

Use Python 3.10 or later. The script reads two public, redacted archives from KimmoZAG/SuperLoad and verifies their SHA-256 digests before analysis. Download the [read-only replay](https://raw.githubusercontent.com/KimmoZAG/SuperLoad/7e6fb4a45a9fccdb63311254184cc93011cfbc31/macro/diagnostics/qwen35-reload-cost-20261218/measurements.json.gz) as `reload.gz` and the [writeback replay](https://raw.githubusercontent.com/KimmoZAG/SuperLoad/9a2e3c069a43f215b64c373a281470b1cce40de5/macro/diagnostics/qwen35-writeback-20261218/measurements.json.gz) as `writeback.gz` outside the repository. From this directory run

```sh
python -B audit.py /path/to/reload.gz /path/to/writeback.gz --out /path/to/new-output
```

Compare [audit.json](audit.json) and [cases.csv](cases.csv) with the regenerated files. The script uses only the standard library. The [read-only analysis](README.md) uses the four timed epochs. The native arm's same-epoch comparison is a self-comparison. Use `recompute_differences` for the six cross-epoch pairs.

Each CSV row identifies one mismatch against the salted control by epoch (1–4), client wave (0–7) and record number. Prompt and candidate lengths are in tokens. Exposure identifies whether the request read a snapshot, only a peer read one, or the wave had no reads. The first differing position is bounded by the two available hashes. Native variants and membership refer to all four timed salted outputs for the same input. The last three fields compare complete sequences within an epoch. The JSON preserves all four changes to admission, including the estimated queue time. The service estimate includes a fixed 20 ms. A 71-page snapshot adds 177.5 ms at 400 MiB/s. For record 150, estimated savings of 225.28 ms exceed the 212.5 ms threshold without queueing. Adding another 71 pending pages raises that threshold to 390 ms.

## Separate writeback experiment

The [writeback report](https://github.com/KimmoZAG/SuperLoad/tree/9a2e3c069a43f215b64c373a281470b1cce40de5/macro/diagnostics/qwen35-writeback-20261218) uses the same 64 input digests. It starts a separate process for each configuration. Response throughput divides generated tokens by summed wave durations, excluding launch, warm-up, controls, cache resets, shutdown and any background work after the timed responses. The first pass starts with an empty store in a warmed process. Each group uses its first salted pass as reference.

| Configuration | First pass, tok/s | Two replays, tok/s | Combined, tok/s | Writes by pass | MiB/rank | Control disagreements / 64 | Service disagreements / 192 |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 0.6.0 synchronous, all | 12.89 | 23.14 | 18.30 | 47/0/0 | 2241 | 2 | 27 |
| 0.7.0 synchronous, filtered | 22.97 | 28.27 | 26.25 | 8/0/0 | 628 | 0 | 19 |
| 0.7.0 asynchronous, filtered | 26.67 | 28.12 | 27.62 | 7/1/0 | 628 | 3 | 22 |
| Asynchronous, batch-invariant mode | 21.13 | 13.13 | 15.03 | 7/1/0 | 628 | 1 | 10 |

The asynchronous advantage over synchronous filtering is confined to the first pass in these observations. One write moves to replay. Total bytes are identical for both filtered configurations. The all-write comparison changes software version as well as policy. The synchronous filtered process reported EngineDeadError at shutdown after all responses, according to the source report. Single starts and incomplete accounting for background writes preclude a sustained throughput claim.

The separate read-only restart verifies both ranks on eight serial and seven concurrent reads. Record 150 is the only serial disagreement (1/9) and was reloaded. The two serial control passes agree. Under eight-way submission, record 150 was recomputed and matched. All seven concurrent disagreements (140, 156, 163, 164, 168, 171, 176) occurred on requests without their own read. The request sets and concurrency differ. Matching file bytes on readback does not test whether the saved state equals a freshly computed state. No restart measurements enter the timed arms.
