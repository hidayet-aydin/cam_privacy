
import cv2
from fastapi.responses import JSONResponse, Response
from fastapi import FastAPI, UploadFile, File, HTTPException

from src.config import settings
from src.yolo import process_image
from src.schema import BlurResponse
from src.contextmanager import lifespan

app = FastAPI(lifespan=lifespan)


@app.get("/health", tags=["Anonymization"], summary="Health Check",)
def health():
    return {
        "status": "healthy"
    }


@app.post("/blur/metric",
          response_model=BlurResponse,
          tags=["Anonymization"],
          summary="Blur faces and license plates",
          description="Uploads an image, detects faces and license plates, applies blur, and returns processing statistics."
          )
def blur_metric(
        file: UploadFile = File(
            ...,
            description="Input image (jpg, jpeg, png)"
        )):

    result = process_image(file)

    return JSONResponse({
        "Faces": result["faces"],
        "Plates": result["plates"],
        "Load": f'{result["load"]:.1f} ms',
        "Inference": f'{result["inference"]:.1f} ms',
        "Blur": f'{result["blur"]:.1f} ms',
    })


@app.post("/blur/image",
          response_class=Response,
          tags=["Anonymization"],
          summary="Blur faces and license plates",
          description="Uploads an image, detects faces and license plates, applies blur, and returns processing statistics.",
          responses={
              200: {
                  "description": "Blurred JPEG image",
                  "content": {
                      "image/jpeg": {}
                  },
              },
              400: {
                  "description": "Invalid image"
              },
              500: {
                  "description": "Image encoding failed"
              },
          },
          )
def blur_image(
        file: UploadFile = File(
            ...,
            description="Input image (jpg, jpeg, png)"
        )):

    result = process_image(file)
    ok, encoded_img = cv2.imencode(
        ".jpg",
        result["image"],
        [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise HTTPException(status_code=500, detail="encode failed")

    return Response(
        headers={
            "Faces": f'{result["faces"]}',
            "Plates": f'{result["plates"]}',
            "Load": f'{result["load"]:.1f} ms',
            "Inference": f'{result["inference"]:.1f} ms',
            "Blur": f'{result["blur"]:.1f} ms',
        },
        content=encoded_img.tobytes(),
        media_type="image/jpeg"
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=settings.HOST,
        port=settings.PORT
    )
