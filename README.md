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

### Features

- Fast YOLO-based inference
- Face anonymization
- License plate anonymization
- GPU acceleration (CUDA supported)
- REST API endpoint via FastAPI
- Easy deployment on Jetson Orin, RTX workstations, or Linux servers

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
    ├── contextmanager.py
    ├── helper.py
    ├── schema.py
    └── yolo.py
```

## Environments (.env)

```sh
FACE_MODEL_PATH="models/yolov8n-face.pt"
PLATE_MODEL_PATH="models/license-plate-detection.pt"
LOCAL_SAVE=False
IMG_WIDTH = 960
IMG_HEIGHT = 768
HOST=0.0.0.0
PORT=3002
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

## Create Service File

```bash
sudo nano /etc/systemd/system/anonymize-agent.service
```

Service configuration:

```ini
[Unit]
Description=Camera Privacy (Anonymizing) Agent
After=network.target

[Service]
Type=simple

User=ubuntu
Group=ubuntu

WorkingDirectory=/opt/anonymize-agent
ExecStart=/opt/anonymize-agent/venv/bin/python /opt/anonymize-agent/main.py
Restart=always
RestartSec=5

Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
```

### Enable Service

```bash
sudo systemctl daemon-reload
sudo systemctl enable anonymize-agent
sudo systemctl start anonymize-agent
```

### Stop Service

```bash
sudo systemctl stop anonymize-agent
```

### Restart Service

```bash
sudo systemctl restart anonymize-agent
```

### Service Status

```bash
sudo systemctl status anonymize-agent
```

### View Logs

Live log streaming:

```bash
sudo journalctl -u anonymize-agent -f
```

Last 100 log entries:

```bash
sudo journalctl -u anonymize-agent -n 100
```
