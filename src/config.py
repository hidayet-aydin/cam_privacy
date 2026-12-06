from pydantic_settings import BaseSettings


# env config
class Settings(BaseSettings):
    FACE_MODEL_PATH: str
    PLATE_MODEL_PATH: str
    HOST: str = "0.0.0.0"
    PORT: int = 3002

    class Config:
        env_file = ".env"


settings = Settings()

FACE_MODEL_PATH = settings.FACE_MODEL_PATH
PLATE_MODEL_PATH = settings.PLATE_MODEL_PATH
