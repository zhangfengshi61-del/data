"""Build paper-format SID artifacts from an aligned catalog and training split."""

import argparse
from dataclasses import asdict
import math
from pathlib import Path
import tempfile

import numpy as np
from scipy.sparse import csr_matrix, save_npz
import torch

from .artifacts import export_capacity, export_codes, profiles, sha256, write_json
from .joint import JointConfig, coefficients_to_sid, encode_all, normalize_embeddings, spherical_kmeans
from .ordering import reorder, target_counts


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=profiles(), help="Use an audited paper configuration")
    parser.add_argument("--embeddings", type=Path, required=True, help="Numeric .npy matrix in zero-based item-ID order")
    parser.add_argument("--train", type=Path, required=True, help="Chronological training-only TSV grouped by user")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--dictionary", type=Path, help="Optional frozen, L2-normalized K-by-d dictionary (.npy)")
    parser.add_argument("--dictionary-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--penalty", type=float, default=0.05, help="Lasso lambda")
    parser.add_argument("--epsilon", type=float, help="Active coefficient threshold")
    parser.add_argument("--rho", type=float, default=0.8, help="NTB near-tie threshold")
    parser.add_argument("--solver-jobs", type=int, default=2)
    parser.add_argument("--torch-threads", type=int, default=2)
    return parser


def encode(options):
    spec = profiles().get(options.profile, {})
    size = options.dictionary_size if options.dictionary_size is not None else spec.get("dictionary_size")
    if size is None:
        raise ValueError("Specify a profile or --dictionary-size")
    if options.profile and (size != spec["dictionary_size"]):
        raise ValueError("The profile fixes the dictionary size. For other K values, omit --profile.")
    config = JointConfig(
        words=size, penalty=options.penalty,
        support_tolerance=options.epsilon if options.epsilon is not None else spec.get("epsilon", 1e-8),
        seed=options.seed if options.seed is not None else spec.get("seed", 2025),
        solver_jobs=options.solver_jobs,
    )
    if (not all(math.isfinite(x) for x in (config.penalty, config.support_tolerance, options.rho))
            or not 0 < options.rho <= 1 or options.torch_threads < 1):
        raise ValueError("Use finite thresholds, rho in (0, 1], and positive CPU thread counts")
    output = options.output.resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    torch.set_num_threads(options.torch_threads)
    paths = {"embeddings": options.embeddings, "train": options.train}
    if options.dictionary is not None:
        paths["dictionary"] = options.dictionary
    inputs = {name: sha256(path) for name, path in paths.items()}
    embeddings = normalize_embeddings(np.load(options.embeddings, allow_pickle=False))
    if spec and len(embeddings) != spec["items"]:
        raise ValueError(f"Expected {spec['items']} catalog items for {options.profile}")
    counts = target_counts(options.train, len(embeddings))
    if options.dictionary is None:
        atoms = spherical_kmeans(embeddings, size, config.kmeans_iterations, config.seed)
    else:
        atoms = torch.as_tensor(np.load(options.dictionary, allow_pickle=False), dtype=torch.float64)
        if (atoms.shape != (size, embeddings.shape[1])
                or not torch.allclose(atoms.norm(dim=1), torch.ones(size, dtype=atoms.dtype), atol=1e-8, rtol=0)):
            raise ValueError("Expected a finite, unit-normalized K-by-d dictionary")
    coefficients, diagnostics = encode_all(embeddings, atoms, config,
                                           lambda done, total: print(f"Lasso-LARS {done}/{total}", flush=True))
    original = coefficients_to_sid(coefficients, 3, config.support_tolerance)
    reordered, ordering = reorder(original.numpy(), coefficients.numpy(), counts, options.rho)
    if any(sha256(path) != inputs[name] for name, path in paths.items()):
        raise RuntimeError("An input file changed during encoding")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sid-build-", dir=output.parent) as temp:
        stage = Path(temp) / "artifacts"
        stage.mkdir()
        np.save(stage / "dictionary.npy", atoms.numpy(), allow_pickle=False)
        save_npz(stage / "coefficients.npz", csr_matrix(coefficients.numpy()))
        np.save(stage / "train_target_counts.npy", counts, allow_pickle=False)
        dataset = spec.get("dataset", "custom")
        before = export_codes(stage, "lars", original, size, dataset)
        after = export_codes(stage, "ntb", torch.from_numpy(reordered), size, dataset)
        export_capacity(stage, size, max(before["max_collision_group"], after["max_collision_group"]))
        write_json(stage / "MANIFEST.json", {
            "dataset": dataset, "profile": options.profile, "items": len(embeddings),
            "config": {**asdict(config), "rho": options.rho, "torch_threads": options.torch_threads},
            "sha256_inputs": inputs, "training_targets": int(counts.sum()),
            "solver": diagnostics, "ordering": ordering,
            "sha256_outputs": {path.relative_to(stage).as_posix(): sha256(path)
                               for path in sorted(stage.rglob("*")) if path.is_file()},
        })
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        stage.rename(output)
    print(f"{ordering['reordered_items']} reordered items, C2 {ordering['c2_before']} -> {ordering['c2_after']}")
    print(output)


if __name__ == "__main__":
    encode(argument_parser().parse_args())
