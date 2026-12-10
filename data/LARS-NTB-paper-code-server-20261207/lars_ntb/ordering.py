"""Fixed-first NTB for three semantic positions, adapted from the P0 controls."""

from collections import Counter
import csv
from pathlib import Path

import numpy as np

MAX_SWEEPS = 30


def target_counts(train_path: Path, item_count: int) -> np.ndarray:
    """Count next-item targets in each user's full chronological training sequence."""
    counts = np.zeros(item_count, dtype=np.int64)
    seen = set()
    previous = None
    with Path(train_path).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        if not {"USER", "ITEM"}.issubset(rows.fieldnames or ()):
            raise ValueError("The training TSV must contain USER and ITEM columns")
        for row in rows:
            user, item = int(row["USER"]), int(row["ITEM"])
            if not 0 <= item < item_count:
                raise ValueError(f"Item {item} has no embedding row")
            if user == previous:
                counts[item] += 1
            else:
                if user in seen:
                    raise ValueError(f"User {user} occurs in multiple blocks in train.txt")
                seen.add(user)
                previous = user
    return counts


def _branch_loads(ids, weights, pad, include_pad=False):
    loads = Counter()
    for (root, second, _), weight in zip(ids.tolist(), weights.tolist()):
        if include_pad or second != pad:
            loads[root, second] += weight
    return loads


def reorder(base, coefficients, counts, rho=0.8, *, max_sweeps=MAX_SWEEPS, include_pad=False):
    """Balance second-level loads while preserving the root, support and PAD mask."""
    base = np.asarray(base)
    coefficients = np.asarray(coefficients)
    counts = np.asarray(counts)
    if base.ndim != 2 or base.shape[1] != 3 or not np.issubdtype(base.dtype, np.integer):
        raise ValueError("Expected an integer [items, 3] code table")
    if coefficients.ndim != 2 or len(coefficients) != len(base) or not coefficients.shape[1]:
        raise ValueError("Coefficient rows must match the code table")
    pad = coefficients.shape[1]
    if np.any((base < 0) | (base > pad)) or not np.isfinite(coefficients).all():
        raise ValueError("SID values must be in [0, K] and coefficients must be finite")
    if counts.shape != (len(base),) or np.any(counts < 0) or not np.issubdtype(counts.dtype, np.integer):
        raise ValueError("Expected one nonnegative integer training-target count per item")
    if not 0 < rho <= 1:
        raise ValueError("rho must be in (0, 1]")
    if not isinstance(max_sweeps, int) or max_sweeps < 1:
        raise ValueError("max_sweeps must be a positive integer")

    active = base != pad
    strengths = np.abs(np.take_along_axis(coefficients, np.minimum(base, pad - 1), axis=1))
    a, b = strengths[:, 1], strengths[:, 2]
    eligible = active.all(axis=1) & (np.minimum(a, b) >= rho * np.maximum(a, b))
    candidates = np.flatnonzero(eligible).tolist()
    weights = counts + 1
    pad_weight = int(weights[base[:, 1] == pad].sum())
    mass = _branch_loads(base, weights, pad, include_pad=include_pad)
    c2_before = sum(value ** 2 for value in mass.values())
    output = base.copy()
    moves = 0
    for sweep in range(1, max_sweeps + 1):
        changed = 0
        for item in candidates:
            root, current, destination = map(int, output[item])
            weight = int(weights[item])
            if mass[root, destination] < mass[root, current] - weight:
                mass[root, current] -= weight
                mass[root, destination] += weight
                output[item, 1:] = destination, current
                changed += 1
        moves += changed
        if changed == 0:
            break

    c2_after = sum(value ** 2 for value in mass.values())
    moved_items = np.any(base != output, axis=1)
    if (c2_after > c2_before or np.any(moved_items & ~eligible)
            or not np.array_equal(base[:, 0], output[:, 0])
            or not np.array_equal(output == pad, ~active)
            or not np.array_equal(np.sort(base, axis=1), np.sort(output, axis=1))):
        raise RuntimeError("NTB invariants failed")
    return output, {
        "eligible_items": int(eligible.sum()), "reordered_items": int(moved_items.sum()),
        "c2_before": c2_before, "c2_after": c2_after, "sweeps": sweep,
        "accepted_swaps": moves, "converged": changed == 0,
        "max_sweeps": max_sweeps, "pad_loads": "include" if include_pad else "exclude",
        "catalog_weight": int(weights.sum()), "excluded_pad_weight": 0 if include_pad else pad_weight,
        "objective_weight": int(weights.sum()) - (0 if include_pad else pad_weight),
    }
