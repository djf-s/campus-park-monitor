import builtins
from importlib import import_module
from importlib.machinery import PathFinder, SourceFileLoader
from pathlib import Path
import pickle
import sys
import threading
from types import SimpleNamespace

import torch

from .aerial import AerialDetector

CORE_DIR = Path(__file__).resolve().parent
_LEGACY_PACKAGES = {'models', 'utils', 'plate_recognition', 'car_recognition'}
_LEGACY_DETECTOR_WEIGHTS = {CORE_DIR / 'weights' / name for name in ('detect.pt', 'yolov5s.pt')}


def _core_import(name, globals=None, locals=None, fromlist=(), level=0):
    package = name.partition('.')[0]
    if level == 0 and package in _LEGACY_PACKAGES:
        qualified = f'{__package__}.{name}'
        module = import_module(qualified)
        return module if fromlist else sys.modules[f'{__package__}.{package}']
    return builtins.__import__(name, globals, locals, fromlist, level)


class _CoreLoader(SourceFileLoader):
    def exec_module(self, module):
        # Vendored inference modules still use script-style absolute imports.
        module.__builtins__ = dict(vars(builtins), __import__=_core_import)
        super().exec_module(module)


class _CoreFinder:
    def find_spec(self, fullname, path, target=None):
        prefix = f'{__package__}.'
        if fullname.startswith(prefix) and fullname[len(prefix):].partition('.')[0] in _LEGACY_PACKAGES:
            spec = PathFinder.find_spec(fullname, path)
            if spec is not None and isinstance(spec.loader, SourceFileLoader):
                spec.loader = _CoreLoader(fullname, spec.origin)
            return spec
        return None


_finder = _CoreFinder()
sys.meta_path.insert(0, _finder)
try:
    # Initialize the vendored modules under their qualified names, even when
    # the project's top-level utils package is already loaded.
    from .models import yolo
    from .plate_recognition.plate_rec import init_model
    from .plate_recognition.color_rec import init_color_model
    from .car_recognition.car_rec import init_car_rec_model
finally:
    sys.meta_path.remove(_finder)


class _LegacyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.partition('.')[0] in _LEGACY_PACKAGES:
            module = f'{__package__}.{module}'
        return super().find_class(module, name)


_LEGACY_PICKLE = SimpleNamespace(__name__='pickle', Unpickler=_LegacyUnpickler, load=pickle.load)


def load_legacy_detector(path, device):
    """Load a trusted local YOLO checkpoint that stores complete model objects."""
    path = Path(path).resolve()
    if path not in _LEGACY_DETECTOR_WEIGHTS:
        raise ValueError(f'Unsupported legacy detector checkpoint: {path}')
    checkpoint = torch.load(path, map_location=device, pickle_module=_LEGACY_PICKLE, weights_only=False)
    model = checkpoint['model'].float().fuse().eval()
    for layer in model.modules():
        if type(layer) in (torch.nn.Hardswish, torch.nn.LeakyReLU, torch.nn.ReLU, torch.nn.ReLU6, torch.nn.SiLU):
            layer.inplace = True
        elif type(layer) is yolo.Conv:
            layer._non_persistent_buffers_set = set()
    return model

class ModelLoader:
    _instance = None
    _load_lock = threading.Lock()
    
    def __new__(cls):
        with cls._load_lock:
            if cls._instance is None:
                instance = super().__new__(cls)
                instance._load_models()
                cls._instance = instance
        return cls._instance

    def _load_models(self):
        self.inference_lock = threading.Lock()
        self.flow_model = None
        self.helmet_detector = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.aerial = AerialDetector(self.device)
        print(f"Loading models on {self.device}...")
        
        # Load Detect Model
        weights = str(CORE_DIR / 'weights/detect.pt')
        self.detect_model = load_legacy_detector(weights, self.device)
        
        # Load Plate Recognition Model
        self.plate_rec_model = init_model(self.device, str(CORE_DIR / 'weights/plate_rec.pth'))
        
        # Load Plate Color Model
        self.plate_color_model = init_color_model(str(CORE_DIR / 'weights/plate_rec_color.pth'), self.device)
        
        # Load Car Color Model
        self.car_color_model = init_car_rec_model(str(CORE_DIR / 'weights/car_rec_color.pth'), self.device)
        
        print("All models loaded successfully.")

    def get_flow_model(self):
        with self._load_lock:
            if self.flow_model is None:
                self.flow_model = load_legacy_detector(CORE_DIR / 'weights/yolov5s.pt', self.device)
            return self.flow_model

    def get_helmet_detector(self):
        with self._load_lock:
            if self.helmet_detector is None:
                from .helmet_detector import HelmetDetector

                self.helmet_detector = HelmetDetector(cuda=self.device.type == 'cuda', standalone=False)
            return self.helmet_detector

    def get_models(self):
        return {
            'device': self.device,
            'detect_model': self.detect_model,
            'plate_rec_model': self.plate_rec_model,
            'plate_color_model': self.plate_color_model,
            'car_color_model': self.car_color_model
        }
