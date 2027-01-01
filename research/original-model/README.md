# The original model, kept as evidence

This is the first DermaScan classifier from early 2026: an EfficientNetB3 over 16 labels that mixed dermoscopy photos (HAM10000) with ordinary photos from a second dataset. The app no longer uses it, and its weights were never in this repository.

It reported 86% accuracy. `audit_split.py` later showed why:

- 93.5% of the test photos taken with an ordinary camera had a cropped, flipped or recoloured copy in the training set.
- 39.0% of the dermoscopy test photos showed a lesion that was also in the training set.
- Even so, it recognised only 34% of melanomas.

`train.py` still contains the cause: `load_splits` splits rows at random instead of grouping them by source photo or lesion. The comments in that file also claim that B3 reaches 85 to 92% on HAM10000 and that B0 is too shallow. Neither claim was tested here.

The replacement is in [`training/`](../../training). The audit needs the original `data/processed/combined_clean.csv` and `data/raw/HAM10000_metadata.csv`, which only the maintainer has. Its results are stored in `content/model-report.json` under `original`.

The saved notebooks show paths relative to the project root. The final cell of `03_model_training_evaluation.ipynb` plots a random test photo. Its saved output is omitted because permission to redistribute the photo is unclear. For a new example, run the notebook locally with the kernel working directory one level below the project root. It expects the original photos, `data/processed/combined_clean.csv`, and the original `skin_model_best.keras` and `class_names.json` files in `models/`.
