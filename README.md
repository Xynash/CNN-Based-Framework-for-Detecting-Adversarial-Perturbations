# CNN-Based-Framework-for-Detecting-Adversarial-Perturbations
## Streamlit classifier demo

The app accepts a cropped GTSRB traffic-sign image in JPEG or PNG format and displays the predicted class and model scores. It loads the evaluated Stage 3 checkpoint from `models/gtsrb_classifier.pt`. The classifier achieved 98.69% accuracy on the official GTSRB test set. Scores shown for individual uploads are uncalibrated softmax outputs. The optional Grad-CAM overlay highlights positive contributions to the predicted class using the last convolutional block. The app displays it beside the uploaded crop. [Grad-CAM reference](https://arxiv.org/abs/1610.02391).

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The Streamlit Community Cloud deployment uses CPU PyTorch on Python 3.12. The detector experiments run separately. The deployment bundle includes the classifier and the CNN trained for the brightness and blur pilot. The `data/` and `checkpoints/` directories remain ignored.

The app displays the pilot detector score and its saved validation threshold separately from the sign prediction. The held-out pilot recall was 15.81% and its original-image false-positive rate was 6.63%. Adversarial-attack performance remains unmeasured.

## Stage 3: clean GTSRB classifier

Run these commands from the repository root with the Python 3.12 virtual environment created during setup.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe train_gtsrb.py train --device cuda
.\.venv\Scripts\python.exe train_gtsrb.py evaluate --device cuda
```

For CPU training, use the PyTorch CPU wheel index (https://download.pytorch.org/whl/cpu) and replace `--device cuda` with `--device cpu`. The official benchmark downloads to `data/`. Checkpoints and reports are written to `checkpoints/gtsrb-baseline/`. Use a fresh `--output` directory for a new training run and provide the same directory to the evaluator.

The Torchvision training archive contains 26,640 images. The script reserves about 15% of its tracks per class for validation and evaluates on all 12,630 images in the official test set. It chooses the checkpoint by validation accuracy, with validation loss as a tiebreaker. The evaluator runs in a separate process, verifies CPU reload, and writes the official test count and accuracy to `test.json`. Training and validation metrics and the selected validation tracks are saved in `training.json`. Streamlit loads the evaluated model from the deployment bundle described above.

Dataset: https://github.com/houbensebastian/GermanTrafficSignBenchmarks

## Stage 4 detector baseline

Run the clean-image Feature Squeezing check after Stage 3.

```powershell
.\.venv\Scripts\python.exe feature_squeezing.py --device cuda
```

The script scores the maximum change in sign-class probabilities after five-bit quantization and 3 by 3 median smoothing. It calibrates on the same 4,110 clean validation images used in Stage 3. The validation target is a 5% false-positive rate. The measured false-positive rate was 4.99% on validation and 6.24% (788 of 12,630) on the official clean test set. The complete report is in `checkpoints/feature-squeezing/clean_report.json`.

Use the frozen calibration threshold to measure false alarms under ordinary image changes.

```powershell
.\.venv\Scripts\python.exe evaluate_benign_controls.py --device cuda
```

All conditions used the same 12,630 official test crops. Feature Squeezing flagged 788 original crops (6.24%), 876 crops after a 20% brightness reduction (6.94%), and 848 after mild 3 by 3 Gaussian blur (6.71%). These are benign-image false alarms. The full report is in `checkpoints/feature-squeezing/benign_report.json`.

The CNN detector consumes an existing labelled image corpus through a CSV with columns `path,split,source_group,label`. Image paths are relative to the CSV directory. Use `train`, `validation`, or `test` for the split and `0` for clean or `1` for perturbed. Assign the original and all related views or modifications of the same source group to one split. Each split needs both labels. Before training, run the command below with `--validate-only` to check that images decode, source groups stay in one split, and identical pixels do not appear across splits or with conflicting labels.

```powershell
.\.venv\Scripts\python.exe train_detector.py data/detector/manifest.csv --device cuda --classifier checkpoints/gtsrb-baseline/classifier.pt
```

The report includes detector accuracy, precision, recall, F1, ROC-AUC and false-positive rate. If the classifier checkpoint is supplied, Feature Squeezing is scored on the same validation and test cohorts. Both methods calibrate thresholds on clean validation images. The clean-only result above measures false alarms. Detector recall on perturbed images requires the labelled corpus.

Baseline reference [Xu, Evans, and Qi](https://doi.org/10.14722/ndss.2018.23198).
