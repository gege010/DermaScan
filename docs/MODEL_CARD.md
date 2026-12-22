# DermaScan model card

## Intended use

Skin education for adults and controlled machine learning research. Not for diagnosis, screening, prescribing or emergency triage. There has been no clinical validation, and the API always reports `clinical_validation: false`. The model is off by default.

## The model

EfficientNetB3 with a 300×300 RGB input and 16 labels: 7 dermoscopy labels from HAM10000 and 9 labels from consumer photos. The file `skin_model_best.keras` is really HDF5 and needs Keras 2.

The saved report gives an accuracy of 0.8562 and a macro F1 of 0.6114 on 2,038 test photos. **Those numbers are inflated and should not be quoted on their own.**

## Data leakage

`scripts/audit_split.py` rebuilds the original random split and looks for test photos that share a source image or lesion with the training set.

| Source | Test photos with a twin in training |
| --- | --- |
| Consumer photos | 969 of 1,036 (93.5%) |
| Dermoscopy photos | 391 of 1,002 (39.0%) |

The consumer dataset already contained cropped, flipped and recoloured copies before it was split. The acne label has 1,148 files made from 41 originals. HAM10000 has several photos of some lesions, and preprocessing dropped `lesion_id`.

Even with that help, melanoma recall is 0.34 and combination skin is never recognised. Per-label results are in `content/model-report.json` and on the app's *Cara kerja* page.

Other known problems: the origin of the extra source is unclear (SD101 in the notebook, SD-198 in an older README), skin types and diseases compete in one classifier, and performance across skin tones has not been measured.

## What the app does with a prediction

- Exposure, contrast, sharpness and size are checked first. An unclear photo gets no prediction.
- The user says whether the photo came from a normal camera or a dermatoscope. If the top label belongs to the other kind, no scores are shown.
- The top three labels are shown as similarity scores, next to a statement that this is not a diagnosis and that the model missed about two in three melanomas.
- `mel`, `bcc`, `akiec` or `SJS-TEN` at a score of 0.10 or more raises the advice to seeing a dermatologist. A photo never lowers the advice.
- A Grad-CAM map shows which areas influenced the first label. EfficientNet tends to produce false peaks in the corner cells, so those cells are limited. The map shows model attention, not the edge of a lesion.
- Changing moles, wounds that do not heal and danger signs never reach the model.

There is no validated detector for photos that are not skin or conditions outside the 16 labels.

## Better training path

`scripts/train_compact.py` trains a smaller model: frozen EfficientNetB0 embeddings with class-balanced logistic regression. It requires a manifest with patient or lesion groups and refuses groups or identical files that cross splits. It has not been trained on a full, grouped dataset yet.

## Before clinical use

Grouped retraining, external and prospective evaluation, per-label sensitivity with uncertainty, calibration, rejection of unknown images, analysis by skin tone, age and device, and review by clinicians and regulators. Passing software tests does not replace any of these.
