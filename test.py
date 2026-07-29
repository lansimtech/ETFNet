from ultralytics import YOLO

if __name__ == '__main__':
    
    model = YOLO(r"/runs/detect/train126/weights/best.pt")
    
    model.val(data=r"ultralytics/cfg/datasets/mydata.yaml", split="test")
    