# CNN-Based-Framework-for-Detecting-Adversarial-Perturbations
## Stage 3: clean GTSRB classifier

Run these commands from the repository root with the Python 3.12 virtual environment created during setup.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe train_gtsrb.py train --device cuda
.\.venv\Scripts\python.exe train_gtsrb.py evaluate --device cuda
```

For CPU training, use the PyTorch CPU wheel index (https://download.pytorch.org/whl/cpu) and replace `--device cuda` with `--device cpu`. The official benchmark downloads to `data/`. Checkpoints and reports are written to `checkpoints/gtsrb-baseline/`. Use a fresh `--output` directory for a new training run and provide the same directory to the evaluator.

The Torchvision training archive contains 26,640 images. The script reserves about 15% of its tracks per class for validation and evaluates on all 12,630 images in the official test set. It chooses the checkpoint by validation accuracy, with validation loss as a tiebreaker. The evaluator runs in a separate process, verifies CPU reload, and writes the official test count and accuracy to `test.json`. Training and validation metrics and the selected validation tracks are saved in `training.json`. The Streamlit deployment continues to use its root `requirements.txt`.

Dataset: https://github.com/houbensebastian/GermanTrafficSignBenchmarks
