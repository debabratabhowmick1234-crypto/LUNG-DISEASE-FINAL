"""Local HTTP interface to the same model used by the Streamlit demo."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from inference import (
    MAX_IMAGE_BYTES,
    ChestXRayClassifier,
    ImageTooLarge,
    InvalidImage,
    Prediction,
    read_image,
)

IMAGE_MEDIA_TYPES = ("image/jpeg", "image/png")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.classifier = ChestXRayClassifier()
    yield


app = FastAPI(
    title="Chest X-ray Classifier",
    description="Educational model demonstration for public or de-identified sample images.",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ready"}


def predict_image(classifier: ChestXRayClassifier, data: bytearray) -> Prediction:
    try:
        image = read_image(data)
    except ImageTooLarge as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except InvalidImage as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result, _ = classifier.predict(image)
    return result


@app.post(
    "/predict",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                media_type: {"schema": {"type": "string", "format": "binary"}}
                for media_type in IMAGE_MEDIA_TYPES
            },
        }
    },
    responses={
        413: {"description": "Image size limit exceeded"},
        415: {"description": "Unsupported request content type"},
        422: {"description": "Unreadable or unsupported image"},
    },
)
async def predict(request: Request) -> Prediction:
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type not in IMAGE_MEDIA_TYPES:
        raise HTTPException(status_code=415, detail="Send image/jpeg or image/png.")

    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="Images must be at most 8 MiB.")
        data.extend(chunk)

    return await run_in_threadpool(predict_image, request.app.state.classifier, data)
