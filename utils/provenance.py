"""Identify the executing source and allow explicitly verified checkpoint migrations."""
import json
from pathlib import Path

from data import file_hash, text_digest

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "configs/initialization.json", "data.py", "engine/__init__.py",
    "engine/objective.py", "engine/trainer.py", "extract_features.py",
    "main.py", "model/__init__.py", "model/freckle.py", "utils/__init__.py",
    "utils/data_loader.py", "utils/provenance.py",
)


def source_identity():
    return text_digest({name: file_hash(ROOT / name) for name in SOURCES})


def compatible_identity(saved, requested):
    if "source" not in saved or saved.keys() != requested.keys():
        return False
    if any(saved[key] != value for key, value in requested.items() if key != "source"):
        return False
    if saved["source"] == requested["source"]:
        return True
    # Both endpoints bind exact source trees. A later edit yields a new digest.
    with (ROOT / "configs" / "checkpoint_compatibility.json").open() as stream:
        verified = json.load(stream)["verified_layout_migrations"]
    return {"from": saved["source"], "to": requested["source"]} in verified
