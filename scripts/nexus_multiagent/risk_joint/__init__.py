"""Standalone joint response experiments, also executable with python -m."""
from pathlib import Path
import sys

# Sibling scripts follow the existing standalone worker import convention.
if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0,str(Path(__file__).parent))
