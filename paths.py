"""Output location used by the solver and reference-study drivers."""
import os
from pathlib import Path

RESULTS_ROOT = Path(os.environ.get("GHE_RESULTS_DIR", Path(__file__).resolve().parent/"results"))
