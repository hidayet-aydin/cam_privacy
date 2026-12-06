from pydantic import BaseModel


class BlurResponse(BaseModel):
    Faces: int
    Plates: int
    Load: str
    Inference: str
    Blur: str
