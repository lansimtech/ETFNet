from ultralytics import YOLO
import torch
import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"

torch.cuda.empty_cache()
torch.cuda.ipc_collect()

if __name__ == '__main__':
    # Load model from last checkpoint
    model = YOLO("/runs/detect/train1/weights/last.pt")

    # Resume training
    model.train(
        data=r"ultralytics/cfg/datasets/mydata.yaml",
        batch=4,
        imgsz=640,
        epochs=100,  
        resume=True,
    )
