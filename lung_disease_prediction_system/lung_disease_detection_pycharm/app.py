import logging
import os

import streamlit as st

from inference import (
    MAX_IMAGE_BYTES,
    SAMPLE_PATH,
    ChestXRayClassifier,
    InvalidImage,
    read_image,
)

LOGGER = logging.getLogger(__name__)
SAMPLE_SOURCE = (
    "https://commons.wikimedia.org/wiki/"
    "File:Normal_posteroanterior_(PA)_chest_radiograph_(X-ray).jpg"
)
CLASS_NAMES = {
    "NORMAL": "Normal",
    "PNEUMONIA": "Pneumonia",
    "TUBERCULOSIS": "Tuberculosis",
}


@st.cache_resource(show_spinner=False)
def load_classifier() -> ChestXRayClassifier:
    return ChestXRayClassifier()


st.set_page_config(page_title="Chest X-ray Classifier", layout="wide")
st.title("Chest X-ray Classifier")
st.write("Explore how a ResNet-18 model classifies a sample radiograph.")
st.info("Educational demo only. Do not use the model for medical decisions.")

data = SAMPLE_PATH.read_bytes()
caption = "Public chest radiograph"
using_sample = True
if os.environ.get("LUNG_DEMO_ALLOW_UPLOADS") == "1":
    uploaded = st.file_uploader(
        "Upload a de-identified sample (JPEG or PNG)",
        type=("jpg", "jpeg", "png"),
        max_upload_size=MAX_IMAGE_BYTES // (1024 * 1024),
    )
    if uploaded is not None:
        data = uploaded.getvalue()
        caption = "Uploaded image"
        using_sample = False

try:
    image = read_image(data)
except InvalidImage as exc:
    st.error(str(exc))
    st.stop()

show_cam = st.checkbox("Show Grad-CAM")
try:
    with st.spinner("Running inference…"):
        result, heatmap = load_classifier().predict(image, include_heatmap=show_cam)
except (OSError, RuntimeError, ValueError):
    LOGGER.exception("Unable to run chest X-ray inference")
    st.error("The model is temporarily unavailable.")
    st.stop()

prediction, preview = st.columns((1, 1))
with prediction:
    st.subheader(f"Model prediction · {CLASS_NAMES[result.label]}")
    if using_sample:
        st.write("Source description for this example: Normal chest.")
    for label, score in result.scores.items():
        st.metric(CLASS_NAMES[label], f"{score:.1%}")
    st.caption("Softmax scores show how the model ranks these three classes.")
    if heatmap is not None:
        st.caption("Grad-CAM highlights areas that contributed to the predicted class.")

with preview:
    if heatmap is None:
        st.image(image, caption=caption, width=320)
    else:
        original, overlay = st.columns(2)
        original.image(image, caption=caption, width="stretch")
        overlay.image(heatmap, caption="Grad-CAM overlay", width="stretch")
    if using_sample:
        st.caption(f"[Sample radiograph by Mikael Häggström · CC0]({SAMPLE_SOURCE}).")
