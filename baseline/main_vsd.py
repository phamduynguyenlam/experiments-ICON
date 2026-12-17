"""Run the pinned ICLR VSD baseline against the shared ICON catalog."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline.vsd.config import parse_args

if __name__ == '__main__':
    from baseline.vsd.adapter import run
    run(parse_args())
