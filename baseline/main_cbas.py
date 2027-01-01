"""CbAS-AR on the shared ICON benchmark catalog."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline.cbas.config import parse_args

if __name__ == '__main__':
    from baseline.cbas.adapter import run
    run(parse_args())
