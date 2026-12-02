"""Extract scalar, per-lane episode information without recording observations."""

import torch


def _lane_value(values, index, lane_count, kind):
    if values is None:
        return None
    tensor = torch.as_tensor(values).reshape(-1)
    if tensor.numel() != lane_count:
        raise ValueError(f"Expected {lane_count} lane values, got {tensor.numel()}")
    return kind(tensor[index].item())


def lane_outcomes(terminated, truncated, infos, episode_indices, *, require_complete=False):
    """Describe chunk outcomes; use pre-reset final_info on auto-reset chunks."""
    term = torch.as_tensor(terminated, dtype=torch.bool).any(dim=1)
    trunc = torch.as_tensor(truncated, dtype=torch.bool).any(dim=1)
    if term.shape != trunc.shape or len(episode_indices) != term.numel():
        raise ValueError("Episode outcome lane counts do not match")
    count = term.numel()
    if "final_info" in infos:
        final_mask = torch.as_tensor(infos.get("_final_info"), dtype=torch.bool).reshape(-1)
        if final_mask.numel() != count or not torch.equal(final_mask, term | trunc):
            raise ValueError("final_info mask does not match completed lanes")
        source = infos["final_info"]
    else:
        source = infos
    episode = source.get("episode", {})
    records = []
    for lane in range(count):
        terminal = bool(term[lane].item())
        timeout = bool(trunc[lane].item())
        completed = terminal or timeout
        row = {
            "lane": lane,
            "episode_index": episode_indices[lane],
            "terminated": terminal,
            "truncated": timeout,
            "success": _lane_value(source.get("success"), lane, count, bool),
            "success_once": _lane_value(episode.get("success_once"), lane, count, bool),
            "return": _lane_value(episode.get("return"), lane, count, float),
            "episode_len": _lane_value(episode.get("episode_len"), lane, count, int),
        }
        for key in ("layout_id", "sim_seed"):
            if key in source:
                row[key] = _lane_value(source.get(key), lane, count, int)
        if require_complete and completed and any(
            row[key] is None for key in ("success_once", "return", "episode_len")
        ):
            raise ValueError("Completed episode is missing required metrics")
        records.append(row)
        if completed:
            episode_indices[lane] += 1
    return records
