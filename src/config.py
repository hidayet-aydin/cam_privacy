from pathlib import Path

from pydantic_settings import BaseSettings


# env config
class Settings(BaseSettings):
    FACE_MODEL_PATH: str
    PLATE_MODEL_PATH: str
    LOCAL_SAVE: bool = True
    IMG_WIDTH: int = 960
    IMG_HEIGHT: int = 768
    HOST: str = "0.0.0.0"
    PORT: int = 3002

    class Config:
        env_file = ".env"


settings = Settings()

LOCAL_SAVE = settings.LOCAL_SAVE
IMG_WIDTH = settings.IMG_WIDTH
IMG_HEIGHT = settings.IMG_HEIGHT
FACE_MODEL_PATH = settings.FACE_MODEL_PATH
PLATE_MODEL_PATH = settings.PLATE_MODEL_PATH

DATA_DIR = Path("output")
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_RESIZE = DATA_DIR / "output_resized.jpg"
OUTPUT_BLUR = DATA_DIR / "output_blurred.jpg"
