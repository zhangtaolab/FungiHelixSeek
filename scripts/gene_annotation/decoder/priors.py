"""Shared empirical intron and exon length penalties for both decoders."""

from functools import lru_cache
from pathlib import Path

import numpy as np

DEFAULT_MODEL_DIR = Path("models/FungiHelixSeek-Anno")
PRIORS_NAME = "fungi_length_priors.npz"
DEFAULT_PRIORS = DEFAULT_MODEL_DIR / PRIORS_NAME


@lru_cache(maxsize=4)
def load_length_priors(path=DEFAULT_PRIORS):
    """Load peak-normalized log probabilities once per file and worker."""
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"Length priors not found at {path}. Download the complete annotation model "
            "or specify --length-priors.")
    with np.load(path, allow_pickle=False) as data:
        tables = []
        for key in ("intron", "exon"):
            if key not in data.files:
                raise ValueError(f"{path}: missing {key} length priors")
            table = data[key]
            if table.ndim != 1 or not table.size or not np.isfinite(table).all():
                raise ValueError(f"{path}: expected a finite, nonempty 1D {key} table")
            table.flags.writeable = False
            tables.append(table)
    return tuple(tables)
