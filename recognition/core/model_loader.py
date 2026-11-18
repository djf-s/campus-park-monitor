import torch
from pathlib import Path
import sys

# 将核心算法目录加入系统路径
CORE_DIR = Path(__file__).resolve().parent
sys.path.append(str(CORE_DIR))

from .models.experimental import attempt_load
from .plate_recognition.plate_rec import init_model
from .plate_recognition.color_rec import init_color_model
from .car_recognition.car_rec import init_car_rec_model

class ModelLoader:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelLoader, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
            
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading models on {self.device}...")
        
        # Load Detect Model
        weights = str(CORE_DIR / 'weights/detect.pt')
        self.detect_model = attempt_load(weights, map_location=self.device)
        
        # Load Plate Recognition Model
        self.plate_rec_model = init_model(self.device, str(CORE_DIR / 'weights/plate_rec.pth'))
        
        # Load Plate Color Model
        self.plate_color_model = init_color_model(str(CORE_DIR / 'weights/plate_rec_color.pth'), self.device)
        
        # Load Car Color Model
        self.car_color_model = init_car_rec_model(str(CORE_DIR / 'weights/car_rec_color.pth'), self.device)
        
        self._initialized = True
        print("All models loaded successfully.")

    def get_models(self):
        return {
            'device': self.device,
            'detect_model': self.detect_model,
            'plate_rec_model': self.plate_rec_model,
            'plate_color_model': self.plate_color_model,
            'car_color_model': self.car_color_model
        }
