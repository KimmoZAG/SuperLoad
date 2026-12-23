"""Isolate projection changes on the decode prefix of an eager mixed batch."""

MODES = ("control", "qkvz", "expert", "both")


def replace_decode_projection(mode, stage, n, module, args, output):
    """Preserve the live prefill rows and bias. Only the leading decode rows may change."""
    if mode not in MODES or stage not in ("qkvz", "expert"):
        raise ValueError("unknown projection or intervention")
    if mode not in (stage, "both") or not n:
        return output, None
    x, = args
    live = output[0] if isinstance(output, tuple) else output
    if x.ndim != 2 or live.ndim != 2 or live.shape[0] != x.shape[0] or not 0 < n < x.shape[0]:
        raise ValueError("expected decode rows followed by prefill rows")
    # Avoid running this post-hook recursively. Use the same module and weights.
    projected = module.forward(x[:n].contiguous())
    if isinstance(projected, tuple) != isinstance(output, tuple):
        raise ValueError("projection return type changed")
    part = projected[0] if isinstance(projected, tuple) else projected
    if part.shape != live[:n].shape or part.dtype != live.dtype or part.device != live.device:
        raise ValueError("decode projection geometry changed")
    merged = live.clone()
    merged[:n].copy_(part)
    result = (merged, *output[1:]) if isinstance(output, tuple) else merged
    return result, (live[:n], part)


def mixed_prefix(meta, rows):
    """Reject padded, speculative and interleaved layouts before changing any rows."""
    n = int(meta.num_decodes)
    if not n or not meta.num_prefills:
        return 0
    if getattr(meta, "spec_sequence_masks", None) is not None:
        raise ValueError("speculative execution unsupported")
    cu = meta.non_spec_query_start_loc.tolist()
    if (n < 0 or n >= rows or len(cu) != n + int(meta.num_prefills) + 1
            or cu[:n+1] != list(range(n+1)) or cu[-1] != rows
            or any(a >= b for a, b in zip(cu, cu[1:]))):
        raise ValueError("unexpected mixed layout")
    return n
