import os

_core_utils_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'recognition', 'core', 'utils'))
if _core_utils_dir not in __path__:
    __path__.append(_core_utils_dir)
