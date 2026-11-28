# Chest X-ray Classifier

This project runs a chest radiograph through ResNet-18 and returns three model scores for **Normal**, **Pneumonia**, and **Tuberculosis**. A Streamlit interface lets you explore the scores and a Grad-CAM heatmap. A FastAPI service exposes the same classifier over HTTP.

**Educational use only.** Use public or de-identified examples. Clinical validation is undocumented, and the outputs should never guide medical decisions.

[Open the live Streamlit demo](https://chest-xray-portfolio-demo.streamlit.app/) · [Read the interview walkthrough](docs/interview.md) · [Open the training notebook](lung_disease_prediction_system/lung_disease_prediction.ipynb)

![Streamlit demo with class scores, the source radiograph, and the Grad-CAM overlay](docs/demo.png)

## Contents

- [Try the live demo](#try-the-live-demo)
- [System architecture](#system-architecture)
- [Run locally](#run-locally)
- [FastAPI reference](#fastapi-reference)
- [Model training](#model-training)
- [Inference and Grad-CAM](#inference-and-grad-cam)
- [Model evaluation](#model-evaluation)
- [Limitations](#limitations)
- [Repository map](#repository-map)
- [Tests and deployment](#tests-and-deployment)
- [Troubleshooting](#troubleshooting)
- [License](#license)
- [Credits](#credits)

## Try the live demo

1. Open the [live demo](https://chest-xray-portfolio-demo.streamlit.app/). It runs the bundled CC0 chest radiograph automatically.
2. Read the three scores and compare the top label with the source description. The source describes a normal chest. The model gives Tuberculosis the highest score at **46.3%**, followed by Pneumonia at **42.9%** and Normal at **10.9%**. Displayed scores are rounded independently.
3. Select **Show Grad-CAM** to see which regions of the resized image contributed to the top model label.

The public app uses the bundled example. The local Streamlit app can enable uploads for additional public or de-identified examples.

## System architecture

Training runs in a Colab notebook and produces a PyTorch state dictionary. Streamlit and FastAPI load that artifact independently and call the same inference module. The hosted Streamlit app runs the model inside its own process.

```mermaid
flowchart TB
    subgraph Training["Offline training"]
        Dataset["Train and test image folders"] --> Notebook["Colab training notebook"]
        Notebook --> Weights["PyTorch checkpoint"]
    end
    Sample["Public sample or opt-in local upload"] --> UI["Streamlit interface"]
    Client["Local HTTP client"] --> API["FastAPI service"]
    UI --> Shared["Shared CPU inference"]
    API --> Shared
    Weights --> Shared
    Shared --> Scores["Top label and three scores"]
    Shared --> Heatmap["Optional Grad-CAM overlay in Streamlit"]
```

| Component | Role |
| --- | --- |
| PyTorch and Torchvision | Rebuild ResNet-18, load the weights, and apply the same normalization used for training. |
| Pillow | Decode and validate JPEG or PNG bytes before inference. |
| Streamlit | Display the bundled image, class scores, and optional Grad-CAM overlay. |
| FastAPI and Uvicorn | Serve the local prediction endpoint and OpenAPI reference. |
| pytest and GitHub Actions | Check the committed model, UI, and HTTP endpoints on CPU. |

## Run locally

Use **Python 3.12–3.14** and 64-bit Windows or Linux with the pinned [PyTorch CPU wheels](https://pytorch.org/get-started/previous-versions/). Git is used for the clone commands. The repository includes the roughly 45 MB checkpoint, so inference can start without running the notebook.

### Windows PowerShell

```powershell
git clone https://github.com/debabratabhowmick1234-crypto/LUNG-DISEASE-FINAL.git
Set-Location LUNG-DISEASE-FINAL/lung_disease_prediction_system/lung_disease_detection_pycharm
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

### Linux

```bash
git clone https://github.com/debabratabhowmick1234-crypto/LUNG-DISEASE-FINAL.git
cd LUNG-DISEASE-FINAL/lung_disease_prediction_system/lung_disease_detection_pycharm
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

Open [localhost:8501](http://127.0.0.1:8501) or the address printed by Streamlit. Leave that terminal running while you use the app.

### Enable uploads locally

Stop the running app, then set `LUNG_DEMO_ALLOW_UPLOADS` to `1` before restarting it with the same localhost command.

```powershell
$env:LUNG_DEMO_ALLOW_UPLOADS = "1"
& .\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

```bash
LUNG_DEMO_ALLOW_UPLOADS=1 .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

The image must be a single-frame JPEG or PNG, at most **8 MiB** and **16 megapixels**. A filename extension alone is insufficient. The decoder checks the file contents and rejects unreadable images.

## FastAPI reference

### Start the service

Run the commands below from `lung_disease_prediction_system/lung_disease_detection_pycharm`. Use a separate terminal to make HTTP requests while Uvicorn is running.

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements-api.txt
& .\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

```bash
.venv/bin/python -m pip install -r requirements-api.txt
.venv/bin/python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

| Method and path | Request | Success response |
| --- | --- | --- |
| `GET /health` | No body | `200` with `{"status":"ready"}` after startup loads the checkpoint. |
| `POST /predict` | Raw JPEG or PNG bytes with `Content-Type: image/jpeg` or `image/png` | `200` with the winning `label` and a `scores` object. |
| `GET /docs` | Open [localhost:8000/docs](http://127.0.0.1:8000/docs) in a browser | Interactive OpenAPI reference. |

### Predict the bundled sample

In a second terminal opened in the app directory, use `curl.exe` on Windows PowerShell or `curl` on Linux.

```powershell
curl.exe -fsS http://127.0.0.1:8000/health
curl.exe -fsS -H "Content-Type: image/jpeg" --data-binary "@demo_assets/public-chest-xray.jpg" http://127.0.0.1:8000/predict
```

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS -H "Content-Type: image/jpeg" --data-binary "@demo_assets/public-chest-xray.jpg" http://127.0.0.1:8000/predict
```

The response for this sample has the following shape. The values below are rounded to four decimal places for readability.

```json
{
  "label": "TUBERCULOSIS",
  "scores": {
    "NORMAL": 0.1086,
    "PNEUMONIA": 0.4287,
    "TUBERCULOSIS": 0.4627
  }
}
```

### Request validation

```mermaid
flowchart TD
    Request["POST /predict"] --> Media{"JPEG or PNG content type?"}
    Media -->|No| Unsupported["415 Unsupported Media Type"]
    Media -->|Yes| Bytes{"Body within 8 MiB?"}
    Bytes -->|No| TooLarge["413 Content Too Large"]
    Bytes -->|Yes| Decode["Open the image and inspect its dimensions"]
    Decode -->|Over pixel limit| TooLarge
    Decode -->|Unreadable or unsupported| Invalid["422 Unprocessable Content"]
    Decode -->|Valid single-frame image| Predict["Run CPU inference"]
    Predict --> Response["200 with label and scores"]
```

| Status | What triggered it | What to check |
| --- | --- | --- |
| `413` | The request body exceeds 8 MiB, or the image exceeds the pixel limit. | Resize the image before sending it. |
| `415` | The request has a missing or unsupported `Content-Type`. | Send raw image bytes with `image/jpeg` or `image/png`. |
| `422` | The decoder rejected the bytes, format, or frame count. | Open the file locally and export it as a single-frame JPEG or PNG. |

The service accepts a binary request body. The curl examples use `--data-binary` so the file content is sent as-is. The prediction endpoint returns only the label and scores. Grad-CAM is available in Streamlit.

## Model training

The [training notebook](lung_disease_prediction_system/lung_disease_prediction.ipynb) reads separate `train` and `test` directories from Google Drive using Torchvision’s `ImageFolder`. Each split has class folders named `NORMAL`, `PNEUMONIA`, and `TUBERCULOSIS`. The notebook uses the test split to generate the classification report and confusion matrix.

```mermaid
flowchart TD
    TrainData["Train folders"] --> TrainBatch["Resize, normalize, and batch images"]
    Pretrained["Initialize ImageNet-pretrained ResNet-18"] --> Freeze["Freeze pretrained parameters"]
    Freeze --> Head["Replace classifier with a 512-to-3 linear layer"]
    TrainBatch --> Training["Train the classifier head using cross-entropy and Adam"]
    Head --> Training
    Training --> Evaluation["Evaluate with model.eval and gradients disabled"]
    TestData["Test folders with the same transforms"] --> Evaluation
    Evaluation --> Report["Classification report and confusion matrix"]
    Training --> Export["Save weights as infectious_model.pth"]
```

| Training detail | Notebook setting |
| --- | --- |
| Initialization | ResNet-18 with ImageNet-pretrained weights. |
| Trainable parameters | The new final linear layer. The notebook keeps the network in training mode during training, so batch-normalization running statistics in the backbone can still update. |
| Input resolution | 224 × 224 pixels with RGB conversion through the Torchvision image loader. |
| Batch size and epochs | 32 images per batch and eight epochs. |
| Loss and optimizer | Cross-entropy and Adam with a learning rate of `0.001`. |
| Output artifact | `model/infectious_model.pth`, a PyTorch state dictionary. |

To rerun the notebook, obtain the underlying dataset and the original split, mount Google Drive in Colab, and set the notebook’s train, test, and output paths to your directories. Check that the class-to-index mapping is identical in both splits before evaluating or replacing the checkpoint. The original dataset and split are unavailable in the repository, so the checkout alone reproduces **inference**, while reproducing training and evaluation requires those inputs.

## Inference and Grad-CAM

[The shared inference module](lung_disease_prediction_system/lung_disease_detection_pycharm/inference.py) rebuilds the original model shape, loads the local state dictionary onto the CPU, and puts the model in evaluation mode. Streamlit caches the classifier across reruns. FastAPI loads it once at service startup.

```mermaid
flowchart TD
    Image["Validated RGB image"] --> Resize["Resize to 224 by 224 pixels"]
    Resize --> Normalize["Convert to a tensor and normalize RGB channels"]
    Normalize --> Batch["Add batch dimension"]
    Batch --> Cam{"Grad-CAM requested?"}
    Cam -->|No| Plain["Run forward pass in inference mode"]
    Cam -->|Yes| Capture["Capture final residual block with gradients enabled"]
    Plain --> Logits["Read the three model logits"]
    Capture --> Logits
    Capture --> Overlay["Weight feature maps and create an overlay"]
    Logits --> Softmax["Convert logits to softmax scores"]
    Softmax --> Label["Pick the largest score"]
```

1. Resize the image to 224 × 224. The model consumes a tensor of shape `[1, 3, 224, 224]`, with the batch dimension first.
2. Apply ImageNet RGB normalization with means `[0.485, 0.456, 0.406]` and standard deviations `[0.229, 0.224, 0.225]`.
3. Read logits in this fixed order: `NORMAL`, `PNEUMONIA`, `TUBERCULOSIS`. Softmax converts the logits to scores that sum to approximately one. The highest score determines the returned label.
4. When Grad-CAM is on, differentiate the top class logit with respect to the final ResNet block’s activations. Average each channel’s gradients across its spatial locations, use those averages to weight the feature maps, and blend the resulting heatmap over the resized image.

The Grad-CAM view shows regions that influenced the model’s chosen class on this input. A highlighted region can include anatomy or image artifacts. It has no validated role in locating disease.

## Model evaluation

The figures below are **saved results from the notebook**, based on **776 test images**. They have not been independently reproduced from the original test dataset. Accuracy was **86%** and macro F1 was **0.85**.

| Class | Precision | Recall | F1 | Test images |
| --- | ---: | ---: | ---: | ---: |
| Normal | 0.92 | 0.60 | 0.73 | 234 |
| Pneumonia | 0.81 | 0.98 | 0.89 | 390 |
| Tuberculosis | 0.92 | 0.93 | 0.92 | 152 |
| Macro average | 0.89 | 0.84 | 0.85 | 776 |
| Weighted average | 0.87 | 0.86 | 0.85 | 776 |

### Confusion matrix

Rows are the notebook’s test labels. Columns are the predictions.

| Actual class | Predicted Normal | Predicted Pneumonia | Predicted Tuberculosis | Total |
| --- | ---: | ---: | ---: | ---: |
| Normal | **140** | 82 | 12 | 234 |
| Pneumonia | 7 | **383** | 0 | 390 |
| Tuberculosis | 5 | 6 | **141** | 152 |

The model correctly labeled **140 of 234** Normal images. It assigned **82** of the remaining Normal images to Pneumonia and **12** to Tuberculosis. That is the clearest error pattern to investigate first.

Precision answers how often predictions for a class matched the test label. Recall answers how often the model found examples with that label. Macro F1 gives each class equal weight, which helps put the overall accuracy in context when class sizes differ.

## Limitations

| Question | What the project can establish |
| --- | --- |
| Does the reported accuracy apply to new hospitals or scanners? | The saved notebook report covers its test split. Performance on independent sites or acquisition settings is unknown. |
| Were patients separated across train and test? | The notebook reads pre-existing folders. Dataset lineage, label provenance, and patient-level separation require verification. |
| How should a score like 46.3% be interpreted? | It is a relative softmax score from three fixed classes. The model’s scores have not been calibrated. |
| Can the model reject an unfamiliar image? | The app checks format and size. The classifier has no abstain class or check that the input depicts a chest X-ray. |
| Does the sample prove external accuracy? | It shows one disagreement with the public source description. A representative external dataset is needed to estimate performance. |

## Repository map

```text
.
├── .github/workflows/test.yml
├── README.md
├── docs/
│   ├── demo.png
│   └── interview.md
└── lung_disease_prediction_system/
    ├── lung_disease_prediction.ipynb
    └── lung_disease_detection_pycharm/
        ├── api.py
        ├── app.py
        ├── demo_assets/public-chest-xray.jpg
        ├── inference.py
        ├── model/infectious_model.pth
        ├── requirements.txt
        ├── requirements-api.txt
        ├── requirements-dev.txt
        └── test_app.py
```

The tree lists the files used by setup, inference, deployment, and tests. The notebook contains training and saved evaluation. `inference.py` owns the class order, image validation, transforms, and model execution.

## Tests and deployment

With the virtual environment active or using its Python executable, run these commands from the app directory.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The four tests cover checkpoint loading from another working directory, agreement between plain inference and Grad-CAM scores, invalid image and pixel limit handling, HTTP responses, and the Streamlit sample flow. [GitHub Actions](.github/workflows/test.yml) runs the suite on Linux with Python 3.12.

The public demo is on **Streamlit Community Cloud** and deploys from the `portfolio-demo` branch. Its entry point is `lung_disease_prediction_system/lung_disease_detection_pycharm/app.py`. The `requirements.txt` file beside it declares the CPU dependencies. Keep `LUNG_DEMO_ALLOW_UPLOADS` unset for a sample-only hosted app. The FastAPI backend has separate local setup instructions above.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| pip reports that it cannot find a Torch or Torchvision wheel. | Verify that the Python executable comes from a supported 64-bit Windows or Linux install and that pip can reach `download.pytorch.org`. Install from the project’s requirements file to use the pinned CPU wheel pair. |
| Streamlit reports that the model is unavailable. | Verify that `model/infectious_model.pth` is present beside the app’s source tree. Check the running terminal for the loading error and run the test suite if you replaced the checkpoint. |
| The uploader is missing. | Start a local Streamlit process with `LUNG_DEMO_ALLOW_UPLOADS=1` set before launch. |
| `POST /predict` returns `415`. | Add the correct `Content-Type` header and pass the image file with `--data-binary`. |
| The local address is in use. | Add `--server.port 8502` to the Streamlit command or `--port 8001` to the Uvicorn command, then update the corresponding URLs. |

## License

The repository’s original source code and written documentation are available under the [MIT License](LICENSE).

The MIT grant excludes the trained model checkpoint, training data, radiographs, and other third-party assets. The bundled demo radiograph has a separate CC0 dedication. Licensing for the checkpoint, original training data, and other sample radiographs is undocumented here.

## Credits

The bundled sample is [Normal posteroanterior chest radiograph, by Mikael Häggström](https://commons.wikimedia.org/wiki/File:Normal_posteroanterior_(PA)_chest_radiograph_(X-ray).jpg), released under CC0 1.0. The copy used by the demo was re-encoded without metadata.
