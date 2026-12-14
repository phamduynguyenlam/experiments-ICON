"""Nevergrad baselines with ICON benchmark flags and maximizing metrics."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline.nevergrad_cli import parse_args


if __name__=='__main__':
    args = parse_args()
    from baseline.runner import run
    run(args)
