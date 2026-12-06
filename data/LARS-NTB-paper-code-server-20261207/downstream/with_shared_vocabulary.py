"""Check and pre-register the matched LARS/NTB vocabulary before running TIGER."""

import hashlib
import json
from pathlib import Path
import runpy
import sys

import transformers
from transformers.tokenization_utils_base import AddedToken


def main():
    trainer, capacity = map(Path, sys.argv[1:3])
    manifest = json.loads(capacity.read_text(encoding="utf-8"))
    for name, expected in manifest["SID_files_sha256"].items():
        with (capacity.parent / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Frozen SID changed: {name}")

    base = transformers.T5Tokenizer

    class CommonTokenizer(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.add_tokens([AddedToken(token, special=False, normalized=False)
                             for token in manifest["reserved_tokens"]])

    transformers.T5Tokenizer = CommonTokenizer
    sys.path.insert(0, str(trainer.parent))
    sys.argv = [str(trainer), *sys.argv[3:]]
    runpy.run_path(str(trainer), run_name="__main__")


if __name__ == "__main__":
    main()
