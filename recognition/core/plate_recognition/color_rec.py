import warnings
import cv2
import torch
import numpy as np
import torch.nn as nn
from torchvision import transforms
from .plateNet import myNet_ocr_color
import os
import sys

plateName=r"#京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新学警港澳挂使领民航危0123456789ABCDEFGHJKLMNPQRSTUVWXYZ险品"
mean_value,std_value=(0.588,0.193)

def init_color_model(model_path,device):
    class_num = 5
    warnings.filterwarnings('ignore')
    
    checkpoint = torch.load(model_path, map_location=torch.device(device))
    cfg = checkpoint['cfg']
    
    # Initialize the correct model architecture
    net = myNet_ocr_color(num_classes=len(plateName), export=True, cfg=cfg, color_num=class_num)
    
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        net.load_state_dict(checkpoint['state_dict'])
    else:
        net.load_state_dict(checkpoint)
        
    net.eval().to(device)
    return net


def plate_color_rec(img,model,device):
    class_name = ['黑色', '蓝色', '绿色', '白色', '黄色']
    
    # Preprocessing matching plate_rec.py
    img = cv2.resize(img, (168, 48))
    img = np.reshape(img, (48, 168, 3))
    img = img.astype(np.float32)
    img = (img / 255. - mean_value) / std_value
    img = img.transpose([2, 0, 1])
    img = torch.from_numpy(img)
    img = img.to(device)
    img = img.view(1, *img.size())

    # Model inference
    # myNet_ocr_color returns (ocr_preds, color_preds) when color_num is set
    preds = model(img)
    
    if isinstance(preds, tuple):
        # The second element is color predictions
        color_preds = preds[1]
    else:
        # Fallback if model structure is different (shouldn't happen with myNet_ocr_color)
        color_preds = preds

    # Get color class
    color_idx = int(torch.argmax(color_preds, dim=1)[0])
    return class_name[color_idx]


if __name__ == '__main__':
    class_name = ['black', 'blue', 'danger', 'green', 'white', 'yellow']
    data_input = cv2.imread("/mnt/Gpan/Mydata/pytorchPorject/myCrnnPlate/images/test.jpg")  # (高，宽，通道(B，G，R)),（H,W,C）
    device = torch.device("cuda" if torch.cuda.is_available else "cpu")
    model = init_color_model("/mnt/Gpan/Mydata/pytorchPorject/Chinese_license_plate_detection_recognition/weights/color_classify.pth",device)
    color_code = plate_color_rec(data_input,model,device)
    print(color_code)
    print(class_name[color_code])
