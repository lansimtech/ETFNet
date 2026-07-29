from ultralytics import YOLO
import torch
import os
from thop import profile, clever_format

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"
torch.cuda.empty_cache()
torch.cuda.ipc_collect()

if __name__ == '__main__':
   
    model = YOLO(r"ultralytics/cfg/models/etfnet/etfnet_P2_CAFEM_TGF.yaml")

    dummy_input = torch.randn(1, 6, 640, 640).to(next(model.model.parameters()).device)
    try:
        flops, params = profile(model.model, inputs=(dummy_input,), verbose=False)
        flops, params = clever_format([flops, params], "%.3f")
        print(f"[INFO] GFLOPs: {flops}, Parameters: {params}")
    except Exception as e:
        print(f"[WARNING] Không thể tính FLOPs: {e}")

    model.train(
        data=r"ultralytics/cfg/datasets/mydata.yaml",
        batch=4,
       # accumulate=2,
        imgsz=640,
        epochs=100,
        #plots=False,
        #optimizer="SGD",
        #optimizer="AdamW",
        #lr0=0.0005,
        #lr0=0.00025,
        #close_mosaic=10,
        #clip_grad=5.0,
        #amp=False,
    )