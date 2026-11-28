"""Image validation, ResNet-18 inference, and optional Grad-CAM."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from threading import Lock

import torch
from PIL import Image
from torch.nn import Linear
from torch.nn.functional import interpolate
from torchvision import models, transforms

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model" / "infectious_model.pth"
SAMPLE_PATH = APP_DIR / "demo_assets" / "public-chest-xray.jpg"
CLASSES = ("NORMAL", "PNEUMONIA", "TUBERCULOSIS")
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
IMAGE_SIZE = (224, 224)
PREPROCESS = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class InvalidImage(ValueError):
    pass


class ImageTooLarge(InvalidImage):
    pass


def read_image(data: bytes | bytearray) -> Image.Image:
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageTooLarge("Images must be at most 8 MiB.")
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ImageTooLarge("Images must be at most 16 megapixels.")
            if getattr(image, "n_frames", 1) != 1:
                raise InvalidImage("Use a single-frame JPEG or PNG.")
            # Decoding here surfaces corrupt files before they reach the model.
            return image.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise ImageTooLarge("Images must be at most 16 megapixels.") from exc
    except (OSError, EOFError, SyntaxError, ValueError) as exc:
        if isinstance(exc, InvalidImage):
            raise
        raise InvalidImage("Upload a readable JPEG or PNG image.") from exc


@dataclass(frozen=True)
class Prediction:
    label: str
    scores: dict[str, float]


class ChestXRayClassifier:
    def __init__(self, model_path: Path = MODEL_PATH):
        model = models.resnet18(weights=None)
        model.fc = Linear(model.fc.in_features, len(CLASSES))
        model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        self._model = model.eval().requires_grad_(False)
        self._lock = Lock()

    def predict(
        self, image: Image.Image, *, include_heatmap: bool = False
    ) -> tuple[Prediction, Image.Image | None]:
        inputs = PREPROCESS(image).unsqueeze(0)
        heatmap = None
        # A shared model can serve several Streamlit sessions or API requests.
        # A CAM hook must only see its own forward pass.
        with self._lock:
            if include_heatmap:
                logits, heatmap = self._predict_with_cam(inputs, image)
            else:
                with torch.inference_mode():
                    logits = self._model(inputs)

        probabilities = logits.softmax(dim=1)[0]
        scores = dict(zip(CLASSES, probabilities.tolist(), strict=True))
        return Prediction(CLASSES[int(probabilities.argmax())], scores), heatmap

    @torch.enable_grad()
    def _predict_with_cam(
        self, inputs: torch.Tensor, image: Image.Image
    ) -> tuple[torch.Tensor, Image.Image]:
        activations = []
        hook = self._model.layer4[-1].register_forward_hook(
            lambda module, args, output: activations.append(output)
        )
        try:
            logits = self._model(inputs.requires_grad_())
        finally:
            hook.remove()

        layer_output = activations[0]
        class_score = logits[0, logits[0].argmax()]
        gradients, = torch.autograd.grad(class_score, layer_output)
        channel_weights = gradients.mean(dim=(2, 3), keepdim=True)

        with torch.no_grad():
            cam = (channel_weights * layer_output).sum(dim=1, keepdim=True).relu()
            cam = interpolate(cam, size=IMAGE_SIZE, mode="bilinear", align_corners=False)[0, 0]
            cam -= cam.min()
            cam /= cam.max().clamp_min(1e-8)
            alpha = Image.fromarray((cam * 170).to(torch.uint8).numpy())
        base = image.resize(IMAGE_SIZE)
        highlight = Image.new("RGB", IMAGE_SIZE, "#ff5d25")
        return logits.detach(), Image.composite(highlight, base, alpha)
