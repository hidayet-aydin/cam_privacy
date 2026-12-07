import time
import threading

import cv2
import numpy as np
from fastapi import UploadFile, HTTPException
from src.config import LOCAL_SAVE, OUTPUT_RESIZE, OUTPUT_BLUR
from src.config import IMG_WIDTH, IMG_HEIGHT


FACE_CONF = 0.35
PLATE_CONF = 0.05
BLUR_KERNEL = 99
BLUR_SIGMA = 30

models = {}

gpu_lock = threading.Lock()


def inference(img):
    face_results = models["face"].predict(
        source=img, imgsz=IMG_WIDTH, conf=FACE_CONF, device=0, quantize="fp16", verbose=False
    )

    plate_results = models["plate"].predict(
        source=img, imgsz=IMG_WIDTH, conf=PLATE_CONF, device=0, quantize="fp16", verbose=False
    )

    return face_results, plate_results


def apply_feathered_blur(img, x1, y1, x2, y2, shape="ellipse"):
    h, w = img.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return False

    pad_ratio = 0.40 if shape == "ellipse" else 0.30
    pad = int(max(bw, bh) * pad_ratio)

    px1 = max(0, x1 - pad)
    py1 = max(0, y1 - pad)
    px2 = min(w, x2 + pad)
    py2 = min(h, y2 + pad)

    roi = img[py1:py2, px1:px2]
    rh, rw = roi.shape[:2]
    if roi.size == 0:
        return False

    blurred_roi = cv2.GaussianBlur(roi, (BLUR_KERNEL, BLUR_KERNEL), BLUR_SIGMA)
    mask = np.zeros((rh, rw), dtype=np.float32)

    if shape == "ellipse":
        center = ((x1 + x2) // 2 - px1, (y1 + y2) // 2 - py1)
        axes = (int(bw * 0.55), int(bh * 0.62))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
        feather = max(15, int(min(bw, bh) * 0.30) | 1)
    else:
        ex = int(bw * 0.06)
        ey = int(bh * 0.10)
        rx1 = max(0, (x1 - px1) - ex)
        ry1 = max(0, (y1 - py1) - ey)
        rx2 = min(rw, (x2 - px1) + ex)
        ry2 = min(rh, (y2 - py1) + ey)
        mask[ry1:ry2, rx1:rx2] = 255.0
        feather = max(11, int(min(bw, bh) * 0.35) | 1)

    mask = cv2.GaussianBlur(mask, (feather, feather), 0) / 255.0
    mask = mask[:, :, None]

    img[py1:py2, px1:px2] = (blurred_roi * mask +
                             roi * (1.0 - mask)).astype(np.uint8)
    return True


def blur(img, face_results, plate_results):
    face_count = 0
    for result in face_results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            if apply_feathered_blur(img, x1, y1, x2, y2, shape="ellipse"):
                face_count += 1

    plate_count = 0
    for result in plate_results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            if apply_feathered_blur(img, x1, y1, x2, y2, shape="rect"):
                plate_count += 1

    return face_count, plate_count


def process_image(file: UploadFile):
    t0 = time.time()
    contents = file.file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(
            status_code=400, detail="invalid image")

    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    load_time = (time.time() - t0) * 1000

    if LOCAL_SAVE:
        cv2.imwrite(OUTPUT_RESIZE, img, [cv2.IMWRITE_JPEG_QUALITY, 95])

    t1 = time.time()
    with gpu_lock:
        face_results, plate_results = inference(img)
    inference_time = (time.time() - t1) * 1000

    t2 = time.time()
    face_count, plate_count = blur(img, face_results, plate_results)
    blur_time = (time.time() - t2) * 1000

    if LOCAL_SAVE:
        cv2.imwrite(OUTPUT_BLUR, img, [cv2.IMWRITE_JPEG_QUALITY, 95])

    print("\n=== RESULT ===")
    print(f"Faces        : {face_count}")
    print(f"Plates       : {plate_count}")
    print(f"Load         : {load_time:.1f} ms")
    print(f"Inference    : {inference_time:.1f} ms")
    print(f"Blur         : {blur_time:.1f} ms")

    return {
        "image": img,
        "faces": face_count,
        "plates": plate_count,
        "load": load_time,
        "inference": inference_time,
        "blur": blur_time,
    }
