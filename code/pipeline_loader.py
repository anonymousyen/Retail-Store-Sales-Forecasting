"""Shared loader letting each preprocessing script run standalone directly from data/train.csv."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))


def load_script_module(filename: str):
    """Dynamically load a sibling numbered script in code/ without package name issues."""
    path = CODE_DIR / filename
    spec = spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_stage_data(
    cached_csv: Path,
    prev_script: str,
    read_csv_kwargs: dict | None = None,
) -> pd.DataFrame:
    """Return cached_csv if on disk; otherwise compute upstream steps in memory from train.csv."""
    if cached_csv.exists():
        return pd.read_csv(cached_csv, **(read_csv_kwargs or {}))
    print(f"{cached_csv.name} not found on disk -> computing upstream step in memory via {prev_script}...")
    prev_module = load_script_module(prev_script)
    return prev_module.prepare_data()
