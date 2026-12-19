"""Per-step prefill admission for aligned Qwen3.5 GDN snapshots."""

from .dynamic import BLOCK

POLICIES = ("shared", "by_state", "by_source", "intact", "single")


def policy(options, mode):
    value = options.get("prefill_policy", "shared")
    if value not in POLICIES:
        raise ValueError(f"prefill_policy must be one of {POLICIES}")
    if value != "shared" and mode != "dynamic":
        raise ValueError("prefill scheduling requires dynamic mode")
    return value


class PrefillGate:
    """Constrain prefill only. The vLLM scheduler owns queues, I/O and decode.

    Never reject the first positive prefill in a step. A smaller native budget
    (or a prompt longer than the budget) must still make forward progress.
    """

    def __init__(self, policy):
        if policy not in POLICIES:
            raise ValueError("unknown prefill policy")
        self.policy = policy
        self.group = None

    def admit(self, offset, prompt, count, *, restored=False):
        if count <= 0 or offset >= prompt:
            return True
        group = restored if self.policy == "by_source" else offset > 0
        if self.group is not None:
            if self.policy == "single":
                return False
            if self.policy in ("by_state", "by_source") and self.group != group:
                return False
            if self.policy == "intact":
                # Preserve the native last aligned boundary, including the
                # shorter suffix that is computed in a separate forward pass.
                boundary = prompt // BLOCK * BLOCK
                target = boundary if offset < boundary else prompt
                if offset + count < target:
                    return False
        self.group = group
        return True
