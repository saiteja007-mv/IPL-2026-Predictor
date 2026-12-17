"""Where the Models/ and Datasets/ folders live."""
import os
from pathlib import Path

# IPL_DATA_ROOT overrides; by default the repo root (parent of this package).
DATA_ROOT: Path = Path(os.environ.get("IPL_DATA_ROOT") or Path(__file__).resolve().parent.parent)
