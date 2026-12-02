"""Hash each policy action chunk and verify that envs received those bytes."""
from collections import Counter
import hashlib
import numpy as np
import torch


def action_fingerprints(actions):
    if torch.is_tensor(actions):
        actions = actions.detach().to(dtype=torch.float32, device="cpu").numpy()
    array = np.asarray(actions)
    if array.ndim != 3 or array.shape[1:] != (50, 14):
        raise ValueError(f"invalid policy action shape: {array.shape}")
    array = np.ascontiguousarray(array, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError("nonfinite policy action")
    return [{"sha256": hashlib.sha256(x.tobytes()).hexdigest(),
             "nonzero": bool(np.any(x != 0))} for x in array]


def batch_fingerprint(actions):
    if torch.is_tensor(actions):
        actions = actions.detach().to(dtype=torch.float32, device="cpu").numpy()
    array = np.ascontiguousarray(actions, dtype=np.float32)
    if array.ndim != 3 or array.shape[1:] != (50, 14) or not np.isfinite(array).all():
        raise ValueError("invalid action batch")
    return hashlib.sha256(array.tobytes()).hexdigest()


def verify_action_transport(policy_rows, chunk_rows, *, expected_lanes, expected_batches=384):
    policy = [x for row in policy_rows if row.get("method") == "action"
              for x in (row.get("actions") or [])]
    received = [x for row in chunk_rows for x in (row.get("actions") or [])]
    if len(received) != expected_lanes or not policy:
        raise ValueError(f"action provenance count mismatch: policy={len(policy)}, env={len(received)}")
    if len(chunk_rows) != expected_batches:
        raise ValueError("environment batch count mismatch")
    policy_batches = [row.get("action_batch_sha256") for row in policy_rows if row.get("method") == "action"]
    env_batches = [row.get("action_batch_sha256") for row in chunk_rows]
    # Batch regrouping is legal; only per-lane action content is mandatory.
    exact_batches = sum((Counter(env_batches) & Counter(policy_batches)).values())
    if not any(x["nonzero"] for x in received):
        raise ValueError("all executed action chunks are zero")
    missing = Counter(x["sha256"] for x in received) - Counter(x["sha256"] for x in policy)
    if missing:
        raise ValueError(f"environment action chunks without matching policy output: {sum(missing.values())}")
    return {"policy_action_rows_including_bootstrap": len(policy),
            "environment_action_rows": len(received),
            "environment_action_batches": len(chunk_rows),
            "optional_exact_batch_matches": exact_batches,
            "nonzero_environment_action_rows": sum(x["nonzero"] for x in received),
            "missing_environment_rows": 0}
