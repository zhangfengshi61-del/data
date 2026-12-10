"""Launch a configurable TIGER or short-SID RPG experiment and record provenance."""

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from lars_ntb.artifacts import ROOT, profiles, read_json, sha256, write_json


def run_spec(options):
    spec = profiles(options.protocol)[options.profile]
    method = options.method
    root = options.data_root.resolve()
    encoding = options.encoding.resolve()
    output = options.output.resolve()
    manifest = read_json(encoding / "MANIFEST.json")
    if (manifest["profile"] != options.profile or manifest["dataset"] != spec["dataset"]
            or manifest["items"] != spec["items"]):
        raise ValueError("Encoding artifacts must match the selected profile and catalog")
    if manifest.get("protocol", "archive") != options.protocol:
        raise ValueError("Encoding protocol differs from launch protocol; select the matching --protocol")
    for name, expected in manifest["sha256_outputs"].items():
        if sha256(encoding / name) != expected:
            raise ValueError(f"Encoded artifact changed: {name}")
    data = root / "Processed" / spec["dataset"]
    split_hashes = {name: sha256(data / name) for name in
                    ("train.txt", "valid.txt", "test.txt", "item.txt", "schema.pkl")}
    if split_hashes["train.txt"] != manifest["sha256_inputs"]["train"]:
        raise ValueError("Training split differs from encoder input")
    backbone = spec["backbone"]
    if options.tiger_search:
        if backbone == "rpg":
            raise ValueError("--tiger-search applies only to TIGER")
        backbone = "tiger_constrained" if options.tiger_search == "constrained" else "tiger"
    if backbone != "rpg" and any(v is not None for v in (
            options.graph_overlap_weight, options.graph_k, options.graph_steps, options.valid_variant)):
        raise ValueError("Graph options apply only to RPG")
    seed = options.seed if options.seed is not None else manifest["config"]["seed"]
    beam = options.beam if options.beam is not None else spec["beam"]
    lr = options.lr if options.lr is not None else spec[f"{method}_lr"]
    eval_batch = options.eval_batch_size if options.eval_batch_size is not None else spec["eval_batch_size"]
    if seed < 0 or beam < 2 or eval_batch < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Invalid seed, beam, evaluation batch size or learning rate")
    config = (options.config or ROOT / "configs" / ("rpg.yaml" if backbone == "rpg" else "tiger.yaml")).resolve()
    flags = ["--root", str(root), "--dataset", spec["dataset"], "--seed", str(seed),
             "--num-beams", str(beam), "--device", options.device, "--num-workers", "0",
             "--description", f"{options.profile}-{method}", "--id", "paper", "--lr", str(lr),
             "--config", str(config), "--eval-batch-size", str(eval_batch)]
    for flag, value in (("--epochs", options.epochs), ("--batch-size", options.batch_size)):
        if value is not None:
            if value < 1:
                raise ValueError(f"{flag} must be positive")
            flags += [flag, str(value)]
    if backbone == "rpg":
        entry = ROOT / "downstream/rpg/rpg3_train.py"
        flags += ["--sid-dir", str(encoding / method), "--result-file", str(output / "rpg_result.json")]
        for flag, value in (("--rpg-graph-overlap-weight", options.graph_overlap_weight),
                            ("--rpg-graph-k", options.graph_k), ("--rpg-graph-steps", options.graph_steps),
                            ("--valid-variant", options.valid_variant)):
            if value is not None:
                flags += [flag, str(value)]
        command = [sys.executable, "-u", str(entry), *flags]
    else:
        entry = ROOT / "downstream" / backbone / "train_t5.py"
        flags += ["--sid-vocab-file", str(encoding / method / "sid_vocab.json"),
                  "--apply-constrained-beam-search", str(backbone == "tiger_constrained")]
        if backbone == "tiger":
            flags += ["--prefix-loss-weight", "0"]
        command = [sys.executable, "-u", str(ROOT / "downstream/with_shared_vocabulary.py"),
                   str(entry), str(encoding / "shared_capacity.json"), *flags]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                         stderr=subprocess.DEVNULL, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--", str(ROOT)],
                                             cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    record = {
        "command": command, "protocol": options.protocol, "profile": options.profile, "method": method,
        "profile_defaults": spec, "encoder_config": manifest["config"], "encoder_audit": manifest["ordering"],
        "training_seed": seed, "lr": lr, "beam": beam, "eval_batch_size": eval_batch, "backbone": backbone,
        "trainer_config_sha256": sha256(config), "trainer_config": str(config),
        "encoding_manifest_sha256": sha256(encoding / "MANIFEST.json"),
        "dictionary_sha256": manifest["sha256_outputs"].get("dictionary.npy"),
        "sid_sha256": manifest["sha256_outputs"].get(f"{method}/codes.npy"),
        "split_sha256": split_hashes, "git_commit": commit, "git_dirty": dirty,
    }
    return command, record, config


def command_for(options):
    return run_spec(options)[0]


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=("v41", "archive"), default="v41")
    parser.add_argument("--profile", required=True, choices=profiles())
    parser.add_argument("--method", required=True, choices=("lars", "ntb"))
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--encoding", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, help="Independent recommender seed")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--beam", "--num-beams", dest="beam", type=int)
    parser.add_argument("--eval-batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--config", type=Path, help="Custom trainer YAML")
    parser.add_argument("--tiger-search", choices=("ordinary", "constrained"))
    parser.add_argument("--graph-overlap-weight", type=float)
    parser.add_argument("--graph-k", type=int)
    parser.add_argument("--graph-steps", type=int)
    parser.add_argument("--valid-variant", choices=("enum", "graph", "seeded_graph", "trie_beam"))
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main():
    options = argument_parser().parse_args()
    command, record, config = run_spec(options)
    if options.dry_run:
        print(json.dumps(record, indent=2))
        return
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(config, output / "trainer_config.yaml")
    if sha256(output / "trainer_config.yaml") != record["trainer_config_sha256"]:
        raise ValueError("Trainer config changed before launch")
    command[command.index("--config") + 1] = str(output / "trainer_config.yaml")
    write_json(output / "launch.json", record)
    subprocess.run(command, cwd=output, check=True)


if __name__ == "__main__":
    main()
