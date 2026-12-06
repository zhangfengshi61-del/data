"""Run a frozen SID attempt with the archived TIGER or short-SID RPG trainer."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from lars_ntb.artifacts import ROOT, profiles, read_json, sha256, write_json


def command_for(options):
    spec = profiles()[options.profile]
    method = options.method
    root = options.data_root.resolve()
    encoding = options.encoding.resolve()
    output = options.output.resolve()
    manifest = read_json(encoding / "MANIFEST.json")
    if (manifest["profile"] != options.profile or manifest["dataset"] != spec["dataset"]
            or manifest["items"] != spec["items"]):
        raise ValueError("The encoding artifacts must come from the selected profile and catalog")
    for name, expected in manifest["sha256_outputs"].items():
        if sha256(encoding / name) != expected:
            raise ValueError(f"Encoded artifact changed: {name}")
    data = root / "Processed" / spec["dataset"]
    for name in ("train.txt", "valid.txt", "test.txt", "item.txt", "schema.pkl"):
        if not (data / name).is_file():
            raise FileNotFoundError(data / name)
    if sha256(data / "train.txt") != manifest["sha256_inputs"]["train"]:
        raise ValueError("The training split differs from the input used to construct NTB weights")

    backbone = spec["backbone"]
    flags = ["--root", str(root), "--dataset", spec["dataset"], "--seed", str(manifest["config"]["seed"]),
             "--num-beams", str(spec["beam"]), "--device", options.device, "--num-workers", "0",
             "--description", f"{options.profile}-{method}", "--id", "paper", "--lr", str(spec[f"{method}_lr"])]
    if backbone == "rpg":
        entry = ROOT / "downstream/rpg/rpg3_train.py"
        flags += ["--config", str(ROOT / "configs/rpg.yaml"), "--sid-dir", str(encoding / method),
                  "--eval-batch-size", str(spec["eval_batch_size"]), "--result-file", str(output / "rpg_result.json")]
        return [sys.executable, "-u", str(entry), *flags]

    entry = ROOT / "downstream" / backbone / "train_t5.py"
    flags += ["--config", str(ROOT / "configs/tiger.yaml"),
              "--sid-vocab-file", str(encoding / method / "sid_vocab.json"),
              "--apply-constrained-beam-search", str(backbone == "tiger_constrained")]
    if backbone == "tiger":
        flags += ["--eval-batch-size", str(spec["eval_batch_size"]), "--prefix-loss-weight", "0"]
    return [sys.executable, "-u", str(ROOT / "downstream/with_shared_vocabulary.py"),
            str(entry), str(encoding / "shared_capacity.json"), *flags]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=profiles())
    parser.add_argument("--method", required=True, choices=("lars", "ntb"))
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--encoding", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="0")
    parser.add_argument("--dry-run", action="store_true", help="Check inputs and print the trainer command")
    options = parser.parse_args()
    command = command_for(options)
    if options.dry_run:
        print(json.dumps(command, indent=2))
        return
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "launch.json", {"command": command, "profile": options.profile, "method": options.method,
                                       "encoding_manifest_sha256": sha256(options.encoding / "MANIFEST.json")})
    subprocess.run(command, cwd=output, check=True)


if __name__ == "__main__":
    main()
