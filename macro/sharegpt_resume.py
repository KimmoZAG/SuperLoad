"""Freeze three disjoint cohorts of ShareGPT session-resumption requests."""

import argparse
import random
from pathlib import Path

from macro.sharegpt_serving import BLOCK_SIZE, ROLES, public_plan, read_conversations
from superload.cli import write_json
from superload.integrations.prefix_store import prefix_key


def build(dataset, model, output):
    from transformers import AutoTokenizer

    seed = 20261218
    rng = random.Random(seed)
    model_context = 8192
    max_output = 16
    session_rate = 40.0
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    samples = {"small": [], "large": []}
    seen = {"small": 0, "large": 0}
    for record, row in enumerate(read_conversations(dataset)):
        if rng.randrange(8):
            continue
        history = []
        previous = None
        for turn, message in enumerate(row["conversations"]):
            role = ROLES.get(message["from"])
            if role is None:
                break
            content = message["value"]
            if role == "user" and history:
                prefix = tokenizer.apply_chat_template(history, tokenize=True, return_dict=False)
                prompt = tokenizer.apply_chat_template(
                    [*history, {"role": role, "content": content}], tokenize=True,
                    return_dict=False, add_generation_prompt=True)
                if len(prompt) > model_context - max_output:
                    break
                common = next((i for i, (a, b) in enumerate(zip(prefix, prompt)) if a != b), len(prefix))
                pages = common // BLOCK_SIZE
                if 2 <= pages <= 6 or 10 <= pages <= 15:
                    if len(prompt) - pages * BLOCK_SIZE <= 256:
                        group = "small" if pages <= 6 else "large"
                        job = {"id": f"s{record}-t{turn}", "token_ids": prompt, "blocks": pages,
                               "trimmed_tokens": 0}
                        previous = group, job
            history.append({"role": role, "content": content})
        if previous is None:
            continue
        group, job = previous
        seen[group] += 1
        samples_in_group = samples[group]
        item = {"record": record, "conversation": row["id"], "requests": [job]}
        if len(samples_in_group) < 60:
            samples_in_group.append(item)
        else:
            replacement = rng.randrange(seen[group])
            if replacement < len(samples_in_group):
                samples_in_group[replacement] = item
    if any(len(group) != 60 for group in samples.values()):
        raise ValueError(f"too few eligible sessions: {seen}")
    for group in samples.values():
        rng.shuffle(group)
    for i in range(3):
        offset = i * 20
        warm = [s for group in samples.values() for s in group[offset:offset + 4]]
        measured = [s for group in samples.values() for s in group[offset + 4:offset + 20]]
        rng.shuffle(warm)
        rng.shuffle(measured)
        sessions = warm + measured
        arrival_ms = 0.0
        prefixes = {}
        for session in sessions:
            session["arrival_ms"] = arrival_ms
            arrival_ms += 1000 * rng.expovariate(session_rate)
            job = session["requests"][0]
            length = job["blocks"] * BLOCK_SIZE
            key = prefix_key(job["token_ids"], length)
            prefixes.setdefault(key, {"blocks": job["blocks"], "token_ids": job["token_ids"][:length + 1]})
        if len(prefixes) != len(sessions):
            raise ValueError("the restored histories must be distinct within a cohort")
        plan = {"model": model, "dataset": dataset.name, "block_size": BLOCK_SIZE,
                "seed": seed, "session_rate": session_rate, "think_ms": 1000,
                "max_context": model_context, "max_output": max_output, "warmup_requests": len(warm),
                "sampling": {"source_sample_prob": 0.125, "eligible": seen, "small_pages": [2, 6],
                             "large_pages": [10, 15], "max_uncached_prompt_tokens": 256},
                "sessions": sessions, "seed_prompts": list(prefixes.values())}
        target = output / f"batch-{i + 1:02d}"
        target.mkdir(parents=True, exist_ok=False)
        write_json(plan, target / "serving-plan.json")
        write_json(public_plan(plan), target / "public-serving-plan.json")
        print(target.name, len(warm), len(measured), sum(item["blocks"] for item in prefixes.values()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.dataset, args.model, args.output)
