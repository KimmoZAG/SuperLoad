# Checking exact output recurrence after restart

Use the two pinned archives from [REPRODUCE.md](REPRODUCE.md). From this directory run

```sh
python -B recurrence.py /path/to/reload.gz /path/to/writeback.gz
python -B test_recurrence.py /path/to/reload.gz /path/to/writeback.gz
```

[recurrence.json](recurrence.json) preserves the 25 original timed disagreements. Each row is keyed by input record and epoch. The program checks both archive hashes, prompt digests, lengths and both ranks' events. Equality requires matching first-token and full 16-token digests for the same input. A null confirmation means the record lay outside that restart's 32-input coverage. A false value means it was covered and produced a different output. The test also changes one verification flag, input digest and rank byte count separately in memory. Each error must stop the comparison.

## What recurred

The original queue-aware arm had 25 disagreements on 12 inputs against same-round salted recomputation. Nine of the 12 had stable salted outputs over four rounds. We compare each later observation with the set of old queue-aware variants for its input after removing every variant seen in any of that input's four old controls.

* The 0.6.0 registered connector restart covers records 129–160. Three of 32 outputs fall outside their original control sets. All three reproduce old variants. Record 143 matches epoch 3, including the first-token difference. Records 153 and 156 match epochs 2 and 4. These are three observations matching five historical rows. The restart lacks a contemporaneous salted arm.
* The 0.7.0 concurrent readback has two local salted passes. They disagree on record 140, whose readback matches the second control. Of the 63 remaining records, six readbacks differ from both controls. Four reproduce old variants (156, 163, 164, 168), while 171 and 176 do not. None of the four read its own snapshot. The read in record 156's wave was for 154. The other three shared a submission wave with 161. The seven verified reads in this run all agree with their two controls.
* Record 156 recurs in both restarts but the variants differ. The 0.7.0 restart matches epochs 1 and 3. A repeated record number alone would miss this distinction. In total the two restarts reproduce variants on six distinct inputs. Inputs have unequal coverage. Repeated historical matches are not independent replications.

## Counterexamples

Among the nine inputs common to the 0.7.0 serial and concurrent checks, 143 has no direct read in either run. Both salted controls agree within each setting and differ across settings. Its unsalted result agrees with its own controls in each setting. This comparison demonstrates reference sensitivity. Concurrency and request population changed together.

For 150, all four local controls agree. The serial read differs and the concurrent recomputation matches. The serial variant does not match any of the four old queue-free outputs. The serial observation cannot be counted as an exact recurrence of the queue-free variant.

Verified reads test file-to-device integrity. They cannot establish numerical equivalence to fresh computation. These post hoc comparisons reuse the same synthetic prompts, with different stores and service configurations. Client waves do not establish internal batch membership. A controlled peer-read toggle is still necessary.
