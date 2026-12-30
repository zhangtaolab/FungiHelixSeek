"""Shared empirical intron and exon length penalties for both decoders."""

from functools import lru_cache
from pathlib import Path

import numpy as np

DEFAULT_PRIORS = Path(__file__).with_name("length_priors.npz")


@lru_cache(maxsize=4)
def load_length_priors(path=DEFAULT_PRIORS):
    """Load peak-normalized log probabilities once per file and worker."""
    with np.load(path) as data:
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
