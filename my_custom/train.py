

from ultralytics import YOLO
import warnings
warnings.filterwarnings('ignore')


model = YOLO(r"/root/autodl-tmp/yolov11-KiTTI-6000/yolov11-main/ultralytics/cfg/models/11/yolo11-NewModule-C3k2_EAB.yaml")
# model.load('/root/autodl-tmp/yolov11-KiTTI-6000/yolov11-main/runs/detect/train/weights/best.pt')
# model.load('yolo11n.pt')

results = model.train(data=r"/root/autodl-tmp/yolov11-KiTTI-6000/yolov11-main/KITTI3/KITTI3.yaml", imgsz=640, epochs=200, batch=32, device=0, optimizer="SGD", workers=12)
metrics=model.val()



