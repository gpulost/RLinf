"""Freeze a verified, representative general_pickup workload description."""
import hashlib
import json
from pathlib import Path


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe_workload(assets_root, *, layout_seed, policy_seed, output):
    """Verify the asset receipt and freeze the actual sorted runtime inventory.

    The asset preparation verifies all source object hashes. Here we independently
    verify the receipt, file presence/sizes and inventory identity, and record
    hashes of each small layout. We do not claim a new full object hash audit.
    """
    root = Path(assets_root).resolve(strict=True)
    manifest_path = root / "discovery.json"
    receipt_path = root / "download-verification.json"
    manifest = json.loads(manifest_path.read_text())
    receipt = json.loads(receipt_path.read_text())
    files = manifest.get("files")
    layouts = manifest.get("layouts")
    if (not isinstance(files, list) or not isinstance(layouts, list) or not layouts
            or receipt.get("revision") != manifest.get("revision")
            or receipt.get("sha_or_git_blob_verified") is not True
            or receipt.get("files") != len(files) or receipt.get("layouts") != len(layouts)):
        raise ValueError("asset verification receipt does not match discovery manifest")
    def locate(relative):
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"missing or unsafe asset path: {relative}")
        return path
    for record in files:
        path = locate(record["path"])
        if path.stat().st_size != record["size"]:
            raise ValueError(f"asset size changed: {record['path']}")
    official = {locate(relative) for relative in layouts}
    layout_dir = root / "Assets/Eval_Layout/RoboDojo/arx_x5/0"
    # SeedManager indexes all numerically sorted filenames, independent of their suffix.
    actual = sorted(layout_dir.glob("general_pickup_*.json"),
                    key=lambda p: int(p.stem.rsplit("_", 1)[1]))
    if len(actual) != len(official) or set(actual) != official:
        raise ValueError("runtime inventory differs from the verified layout inventory")
    rows = [{"runtime_layout_id": i, "path": str(path.relative_to(root)), "sha256": _sha(path)}
            for i, path in enumerate(actual)]
    data = {"task": "general_pickup", "asset_revision": manifest["revision"],
            "asset_manifest_sha256": _sha(manifest_path), "asset_receipt_sha256": _sha(receipt_path),
            "layout_rng_seed": layout_seed, "policy_seed_base": policy_seed,
            "inventory": rows, "episodes": "fixed seeds with independently sampled runtime layouts",
            "selection_note": "native random layout selection; retries and early termination can diverge between runs"}
    Path(output).write_text(json.dumps(data, indent=2) + "\n")
    return data


def validate_native_worlds(topology):
    """Reject a reported world with the wrong task or native episode limit."""
    for rank in topology:
        for stage in rank["stages"]:
            for world in stage:
                if world.get("task_name") != "general_pickup" or world.get("native_step_limit") != 200:
                    raise ValueError(f"unexpected general_pickup native world contract: {world}")
