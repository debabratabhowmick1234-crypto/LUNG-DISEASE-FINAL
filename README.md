# Chest X-ray Classifier

A portfolio project that uses ResNet-18 to classify a chest X-ray as Normal, Pneumonia, or Tuberculosis. The Streamlit demo runs a bundled public radiograph through the model and can show a Grad-CAM overlay. A FastAPI service exposes the same inference pipeline.

[Open the live Streamlit demo](https://chest-xray-portfolio-demo.streamlit.app/)

**Educational use only.** Use public or de-identified examples. A prediction is a model output and should never be used to make a medical decision.

![Streamlit demo showing class scores, the source radiograph, and the Grad-CAM overlay](docs/demo.png)

## Run locally

Use Python 3.12–3.14 on 64-bit Linux or Windows with the [PyTorch CPU wheels](https://pytorch.org/get-started/previous-versions/). From the repository root, create an environment, activate it, and install the app dependencies.

```bash
cd lung_disease_prediction_system/lung_disease_detection_pycharm
python -m venv .venv
# Linux
source .venv/bin/activate
# On Windows PowerShell, use .\.venv\Scripts\Activate.ps1 instead.
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Open the local address printed by Streamlit. The sample loads automatically. Check **Show Grad-CAM** to see which regions contributed to the model’s selected class. The overlay does not establish where disease is present.

To enable the uploader for a local session, set `LUNG_DEMO_ALLOW_UPLOADS=1` before starting Streamlit. In PowerShell, use `$env:LUNG_DEMO_ALLOW_UPLOADS = "1"`. The default demo uses only the bundled example.

## Run the API

From the same directory:

```bash
python -m pip install -r requirements-api.txt
python -m uvicorn api:app
curl http://127.0.0.1:8000/health
curl -H "Content-Type: image/jpeg" --data-binary "@demo_assets/public-chest-xray.jpg" http://127.0.0.1:8000/predict
```

Call `curl.exe` on Windows if `curl` resolves to a PowerShell alias.

| Endpoint | Behavior |
| --- | --- |
| `GET /health` | Returns `{"status":"ready"}` after the process has loaded its checkpoint. |
| `POST /predict` | Accepts raw JPEG or PNG bytes and returns a `label` and `scores` keyed by class. |
| `GET /docs` | Opens the interactive OpenAPI reference. |

Inputs must be single-frame JPEG or PNG images of at most 8 MiB and 16 megapixels. The API returns 413 for size limits, 415 for an unsupported request content type, and 422 for an unreadable or unsupported image. The API runs separately from the hosted Streamlit interface.

## Training and inference

The [training notebook](lung_disease_prediction_system/lung_disease_prediction.ipynb) loads class folders with Torchvision, initializes an ImageNet-pretrained ResNet-18, freezes its pretrained parameters, and trains a three-output classification head. Training uses cross-entropy and Adam. The notebook saves the model’s weights as a PyTorch state dictionary.

At inference, the [shared model module](lung_disease_prediction_system/lung_disease_detection_pycharm/inference.py) converts the image to RGB, resizes it to 224 × 224, and applies the training normalization. The checkpoint runs on CPU. Softmax converts the logits into class scores. Those scores sum to one and have not been calibrated.

The notebook depends on a dataset mounted from Google Drive. The repository provides the checkpoint for inference. Reproducing training and evaluation requires the underlying dataset and its original split.

## Reported evaluation

These results come from the notebook’s saved output. The original test dataset was unavailable for an independent rerun.

| Class | Precision | Recall | F1 | Images |
| --- | ---: | ---: | ---: | ---: |
| Normal | 0.92 | 0.60 | 0.73 | 234 |
| Pneumonia | 0.81 | 0.98 | 0.89 | 390 |
| Tuberculosis | 0.92 | 0.93 | 0.92 | 152 |
| Macro average | 0.89 | 0.84 | 0.85 | 776 |

Overall accuracy was **86%**. Normal recall was the weakest, so about four in ten Normal images in this split received another label. Dataset provenance, patient-level separation, and performance on external images remain unverified.

The bundled radiograph illustrates the problem. Its source describes a normal chest, while the checkpoint assigns its highest score to Tuberculosis. A single example cannot establish how the model performs on external data.

## Tests and interview walkthrough

From the app directory, install test dependencies and run:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The tests load the committed checkpoint, compare predictions with and without Grad-CAM, exercise the sample in Streamlit, and check API responses for valid and invalid inputs.

Use the [interview walkthrough](docs/interview.md) to rehearse the project. The bundled sample is a [CC0 radiograph by Mikael Häggström](https://commons.wikimedia.org/wiki/File:Normal_posteroanterior_(PA)_chest_radiograph_(X-ray).jpg). The bundled copy was re-encoded without metadata.
