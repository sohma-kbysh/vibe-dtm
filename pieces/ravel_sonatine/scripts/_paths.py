"""Where this piece and the shared repository are.

ROOT is this piece's folder (pieces/<name>/: midi/, score/, renders/, ...);
REPO is the repository around it (dtm/, libraries/, research/, _tools.nosync/).
Importing this module also puts the shared engines in dtm/ (bbc, sso, organ,
hall, onsets) on the import path, after this folder, so a piece can shadow an
engine with its own copy.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
_DTM = str(REPO / "dtm")
if _DTM not in sys.path:
    sys.path.insert(1, _DTM)
