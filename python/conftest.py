"""Make `python/` the import root for all subpackages (eval, sizing, etc.)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
