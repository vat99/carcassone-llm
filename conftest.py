"""Ensure the repo root is importable so `arena` and `wingedsheep` resolve when
pytest runs from any directory."""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
