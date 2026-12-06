import torch
import numpy as np
from ultralytics import YOLO

from fastapi import FastAPI
from contextlib import asynccontextmanager

from src.yolo import models
from src.config import IMG_WIDTH, IMG_HEIGHT
from src.config import FACE_MODEL_PATH, PLATE_MODEL_PATH


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        print("PyTorch :", torch.__version__)
        print("CUDA    :", torch.version.cuda)

        if torch.cuda.is_available():
            print("GPU     :", torch.cuda.get_device_name(0))

        print("Warmup...")
        models["face"] = YOLO(FACE_MODEL_PATH)
        models["plate"] = YOLO(PLATE_MODEL_PATH)

        dummy_img = np.zeros((IMG_WIDTH, IMG_HEIGHT, 3), dtype=np.uint8)
        models["face"].predict(source=dummy_img, imgsz=IMG_WIDTH,
                               device=0, quantize="fp16", verbose=False)
        models["plate"].predict(source=dummy_img, imgsz=IMG_WIDTH,
                                device=0, quantize="fp16", verbose=False)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            print("Initialization completed.")
            yield

    finally:
        # gratefully close
        print("Shutting down application...")
        models.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("Application shutdown completed.")
