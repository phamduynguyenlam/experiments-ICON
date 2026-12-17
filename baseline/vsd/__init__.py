"""ICON adapters for the pinned ICLR VSD implementation."""
import importlib.util
from pathlib import Path
import sys


def load_upstream():
    directory = Path(__file__).parent/'upstream'/'vsd'
    if 'vsd' in sys.modules:
        if Path(sys.modules['vsd'].__file__).resolve() != (directory/'__init__.py').resolve():
            raise RuntimeError('A different vsd package is already imported')
        return
    spec = importlib.util.spec_from_file_location('vsd',directory/'__init__.py',
                                                 submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    sys.modules['vsd'] = module
    spec.loader.exec_module(module)
