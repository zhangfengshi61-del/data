"""Portable experiment profiles and integrity-checked encoder exports."""

from collections import Counter
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def profiles():
    """Resolve one set of common defaults and dataset/backbone overrides."""
    config = read_json(ROOT / "configs/protocols.json")
    return {name: {**config["defaults"], **spec}
            for name, spec in config["profiles"].items()}


def export_codes(directory, name, codes, pad, dataset):
    import numpy as np

    from .joint import make_vocab

    folder = directory / name
    folder.mkdir()
    ids = codes.numpy()
    sizes = Counter(map(tuple, ids.tolist()))
    meta = {
        "dataset": dataset, "method": name, "M": 3, "shared": True,
        "num_pos_tokens": pad + 1, "pad_token_id": pad, "n_items": len(ids),
        "unique_sids": len(sizes), "max_collision_group": max(sizes.values()),
        "collision_rate": (len(ids) - len(sizes)) / len(ids),
    }
    np.save(folder / "codes.npy", ids, allow_pickle=False)
    write_json(folder / "sid_vocab.json", make_vocab(codes))
    write_json(folder / "META.json", meta)
    return meta


def export_capacity(directory, size, largest_group):
    tokens = [f"<sid_0_{index}>" for index in range(size + 1)]
    suffixes = [f"<sid_c_{index}>" for index in range(largest_group)]
    paths = ("lars/sid_vocab.json", "ntb/sid_vocab.json")
    write_json(directory / "shared_capacity.json", {
        "reserved_tokens": ["<SID>", "</SID>", *sorted(tokens + suffixes)],
        "SID_files_sha256": {name: sha256(directory / name) for name in paths},
    })
