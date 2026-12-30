# DermaScan model card

## Intended use

Skin education for adults and controlled machine learning research. Not for diagnosis, screening, prescribing or emergency triage. There has been no clinical validation, and the API always reports `clinical_validation: false`. The model is off by default.

## The model

| | |
| --- | --- |
| Architecture | EfficientNetB0 pretrained on ImageNet, fine-tuned end to end, 224 × 224 input |
| Task | Seven lesion types in dermatoscope photos |
| Data | HAM10000: 10,015 photos of 7,470 lesions, from Vienna and Queensland |
| Split | By lesion: 8,528 training and 1,487 validation photos |
| Test | Official ISIC 2018 Task 3 test set: 1,512 photos |
| Training | 10 epochs, AdamW with cosine decay, averaged weights, class weights by the square root of inverse frequency, `training/train.py` |
| Served as | One ONNX file of 16 MB with logits and class activation maps, plus `dermoscopy.json` with labels, temperature and threshold |

No epoch was picked by hand or by validation score. The temperature and the review threshold were set on validation lesions. The threshold aims to flag 95% of malignant validation photos.

The published file comes from a second training run. The file of the first run was not kept, so the same code, data and settings were run again, and every number below was measured on the new file. The first run scored slightly higher: 81.1% accuracy, 65.7% balanced accuracy and the same 95.3% of melanomas flagged. The difference shows how much one training run can vary. No setting was changed after either run was scored, and the better run was not picked.

The file is in the [model-v1 release](https://github.com/gege010/DermaScan/releases/tag/model-v1), for noncommercial use.

## Results on the official test set

| Measure | Result | 95% interval |
| --- | --- | --- |
| Balanced accuracy | 64.6% | 60.3% to 68.9% |
| Accuracy | 79.1% | 77.2% to 80.9% |
| Macro F1 | 0.677 | 0.635 to 0.715 |
| Melanoma AUC | 0.923 | 0.905 to 0.941 |
| Malignant AUC | 0.926 | 0.912 to 0.939 |
| Malignant lesions flagged for review | 95.4% | 92.8% to 97.7% |
| Melanomas flagged for review | 95.3% | 91.8% to 98.2% |
| Harmless lesions not flagged | 64.6% | 62.0% to 66.9% |

The fitted temperature lowered the expected calibration error from 0.083 to 0.031. Accuracy looks better than balanced accuracy because 60% of the test photos are common moles.

| Label | Test photos | Recall | 95% interval | Precision |
| --- | --- | --- | --- | --- |
| Actinic keratosis | 43 | 46.5% | 30.2% to 62.8% | 58.8% |
| Basal cell carcinoma | 93 | 69.9% | 61.3% to 79.6% | 67.0% |
| Benign keratosis | 217 | 71.9% | 65.9% to 77.4% | 64.7% |
| Dermatofibroma | 44 | 59.1% | 45.5% to 72.8% | 86.7% |
| Melanoma | 171 | 65.5% | 59.1% to 72.5% | 54.1% |
| Common mole | 909 | 87.9% | 85.6% to 89.9% | 90.4% |
| Vascular lesion | 35 | 51.4% | 34.3% to 68.6% | 94.7% |

The intervals come from 1,000 bootstrap samples within each label. The test set has no lesion identifiers, so photos of the same lesion count as independent and the intervals may be slightly too narrow.

`training/twins.py` compared every test photo with its closest training photos. Four of the 1,512 show a lesion that is also in training. The check finds 82% of the pairs that are known, so there may be one or two more. Without the four, balanced accuracy is 64.4% and the share of melanomas flagged stays at 95.3%.

`content/model-report.json` holds every number, including the confusion matrix. The app shows them on the *Cara kerja* page.

### By source

| Source | Test photos | Accuracy | Malignant AUC |
| --- | --- | --- | --- |
| Other clinics | 316 | 68.0% | 0.890 |
| Queensland | 267 | 63.3% | 0.810 |
| Vienna | 928 | 87.4% | 0.956 |

The model does best on photos from Vienna, where most of its training photos were taken, and worst on photos from Queensland. Expect a further drop on photos from a new clinic. One test photo has no stated source.

## What this does not show

- **Skin tone.** The photos come from Austria and Australia and carry no skin tone labels. Performance on Indonesian skin is unknown.
- **Palms, soles and nails.** Only 7 of the 10,015 training photos are tagged as acral, and 319 as foot. Melanoma in Asian patients often appears there. The app never sends such complaints to the model.
- **Phone photos.** The model has only seen dermatoscope photos. The app does not send it anything else, but relies on the user to say how the photo was taken.
- **Other conditions.** The model always picks one of seven labels. It cannot say "none of these", and nothing detects photos that are not skin.

## What the app does with a prediction

- Exposure, contrast, sharpness and size are checked first. An unclear photo gets no prediction.
- The top three labels are shown as similarity scores, next to a statement that this is not a diagnosis and how many melanomas the model misses.
- If melanoma, basal cell carcinoma and actinic keratosis together reach the review threshold, or one of them comes first, the advice rises to seeing a dermatologist. A photo never lowers the advice.
- A class activation map shows which areas influenced the first label. It shows model attention, not the edge of a lesion.
- Changing moles, dark marks on palms or nails, wounds that do not heal and danger signs never reach the model.

## How much a random split flatters

`training/leakage.py` trains the same classifiers on frozen ImageNet features and changes only the split. Values are balanced accuracy, the mean of five runs with the standard deviation.

| Classifier | Random split | Split by lesion | Official test set |
| --- | --- | --- | --- |
| Copy the nearest photo | 46.7% ± 2.8 | 32.4% ± 1.4 | 32.1% ± 1.5 |
| Logistic regression | 68.3% ± 2.2 | 60.9% ± 2.2 | 55.8% ± 1.2 |

37% of the photos in a random test split show a lesion that is also in training. The nearest-photo classifier can only copy, so it shows the effect most clearly: split by lesion, it scores the same as on the official test set. The original DermaScan model was scored on a random split; see [its audit](../research/original-model/README.md).

## Before clinical use

Data from Indonesian patients, external and prospective evaluation, analysis by skin tone, age and device, rejection of unknown images, and review by clinicians and regulators. Passing software tests does not replace any of these.
