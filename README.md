# Camera Privacy (Anonymizing) PoC

A simple Proof of Concept (PoC) service for anonymizing sensitive information in camera images.

The service detects:

- 👤 Human faces using YOLO Face
- 🚘 Vehicle license plates using YOLO License Plate Detection

Detected regions are automatically blurred before the processed image is returned or saved.

## Use Cases

- Smart city cameras
- Factory logistics vehicles
- AGV monitoring systems
- Micro-mobility data collection
- Edge AI camera applications
- Privacy-compliant image storage

## Package Installation

```sh
pip install -r requirements.txt
```

or

```sh
pip install numpy opencv-python ultralytics torch torchvision omegaconf fastapi uvicorn python-multipart
```

## Models

### Face Detection

Model (2026-12-06):
[https://huggingface.co/deepghs/yolo-face/tree/main](https://huggingface.co/deepghs/yolo-face/tree/main)

Configuration:

```python
FACE_MODEL_PATH = "./models/yolov8n-face.pt"
```

### Plate Detection

Model (2026-12-06):
[https://huggingface.co/Koushim/yolov8-license-plate-detection/tree/main](https://huggingface.co/Koushim/yolov8-license-plate-detection/tree/main)

Configuration:

```python
PLATE_MODEL_PATH = "./models/license-plate-detection.pt"
```

### Features

- Fast YOLO-based inference
- Face anonymization
- License plate anonymization
- GPU acceleration (CUDA supported)
- REST API endpoint via FastAPI
- Easy deployment on Jetson Orin, RTX workstations, or Linux servers

## Project Structure

```sh
.
├── docs
│   └── local.test.sh
├── LICENSE.txt
├── main.py
├── models
│   ├── license-plate-detection.pt
│   └── yolov8n-face.pt
├── README.md
├── requirements.txt
└── src
    ├── config.py
    └── yolo.py
```

## Running the Service

Start the API:

```sh
python main.py
```

or

```sh
uvicorn main:app --host 0.0.0.0 --port 8000 --reload --workers 1
```

## Local Testing

- Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)
- ReDoc: [http://localhost:8000/redoc](http://localhost:8000/redoc)
- OpenAPI JSON: [http://localhost:8000/openapi.json](http://localhost:8000/openapi.json)

Or, run the provided test script:

```sh
./docs/local.test.sh
```
