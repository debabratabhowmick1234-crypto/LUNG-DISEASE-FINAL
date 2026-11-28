# Interview walkthrough

## The 60-second version

“This is a three-class chest X-ray classifier. The training notebook uses an ImageNet-pretrained ResNet-18 and trains a new classification head for Normal, Pneumonia, and Tuberculosis. The Streamlit demo and FastAPI backend use the same preprocessing and checkpoint. The notebook reports 86% accuracy, but Normal recall was only 60%. I’d prioritize tracing those errors and testing on a documented, patient-separated dataset from another source.”

Then name the parts you personally built, tested, or changed. Keep those separate from changes you reviewed or inherited.

## Three-minute demo

1. Open the [live Streamlit demo](https://chest-xray-portfolio-demo.streamlit.app/). Point out the three scores and how the top model label differs from the source description of the image.
2. Toggle Grad-CAM. Explain that it uses gradients flowing into the last residual block to highlight regions that influence the selected class.
3. Open the API docs or run the README’s curl example and show that the service returns the same label and scores.
4. Open the notebook’s classification report. Explain why 86% overall accuracy can hide 60% recall for Normal.

## Questions to rehearse

| Question | What to cover |
| --- | --- |
| Why ResNet-18? | Residual connections let blocks learn updates to their inputs. A small pretrained network is a practical starting point for transfer learning and CPU inference. |
| Which weights changed during training? | Adam updates the new classification head’s parameters. Training mode can also update batch-normalization running statistics in the frozen backbone. |
| Why normalize at inference? | The checkpoint expects inputs preprocessed the same way as the training images. An RGB image enters the network with shape `[1, 3, 224, 224]`. |
| What is the difference between evaluation mode and inference mode? | Evaluation mode changes how layers such as batch normalization behave. Inference mode skips autograd bookkeeping. Grad-CAM needs gradients, so it uses an evaluation-mode forward pass with autograd enabled. |
| What do 86% accuracy and 0.85 macro F1 mean? | Accuracy counts all correct predictions. Macro F1 gives each class equal weight. Recall tells you how often a true example of a class is retrieved. |
| What do you know about the data split? | The notebook reads existing train and test directories. Verify dataset sources, labels, and patient-level separation before making claims about generalization. |
| What would you improve first? | Review false positives for Pneumonia and misses for Normal, verify split provenance, then evaluate the checkpoint on an independent set. |
| What does the API add? | A documented HTTP interface for other clients, consistent preprocessing, startup checkpoint loading, and bounded image inputs. |
