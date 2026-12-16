# AI-Generated Image Detection on CIFAKE (CECS 456 – Project 1)

Author: **[Your Name]** (individual project – all code, models and experiments are by the author)

Binary classifier that separates real photographs (CIFAR-10) from AI-generated images
(Stable Diffusion v1.4) in the CIFAKE dataset, and a study of how JPEG compression,
Gaussian blur and Gaussian noise change its predictions.

Models compared (same data split, same test images):

| Run | Model | Training |
|---|---|---|
| `simplecnn` | Custom 6-conv CNN (~0.81 M params), from scratch | crop + flip augmentation |
| `resnet18` | ImageNet-pretrained ResNet-18 adapted to 32×32, fully fine-tuned | crop + flip augmentation |
| `simplecnn_robust` | Same custom CNN | crop + flip + random JPEG/blur/noise (p = 0.5) |

## 1. Install

Python 3.10+.

```bash
git clone https://github.com/Kyzaqu/cifake-detector.git && cd cifake-detector
pip install -r requirements.txt
```
A CUDA GPU is recommended (a free Google Colab T4 works). CPU also works but the
full ResNet-18 run takes hours; use the `QUICK=1` option below to check on CPU.

## 2. Get the data

Dataset: *CIFAKE: Real and AI-Generated Synthetic Images* (Bird & Lotfi, 2024), Kaggle:
<https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images>

**Option A – Kaggle API.** On Kaggle → Settings → API, create a token, then make it available
to the Kaggle tool (an older `~/.kaggle/kaggle.json` file also works):
```bash
pip install -U kaggle
export KAGGLE_API_TOKEN=<your token>
bash scripts/download_data.sh
```
**Option B – manual:** download the zip from the page above and extract it so the folders are
```
data/cifake/train/REAL  data/cifake/train/FAKE   (50,000 + 50,000 images)
data/cifake/test/REAL   data/cifake/test/FAKE    (10,000 + 10,000 images)
```
Then build the cache and the validation split (≈1–2 min):
```bash
python src/prepare_data.py
```
This writes `data/cache/cifake.npz`, the file lists of every split, and
`data/cache/data_summary.json` (class counts and duplicate checks).

## 3. Reproduce everything (train + evaluate + compare)

```bash
bash scripts/run_all.sh          # full experiment, all numbers and figures in the report
QUICK=1 bash scripts/run_all.sh  # fast sanity run: 10k training images, 2 epochs per model
```
Or step by step:
```bash
python src/train.py --model simplecnn --out runs/simplecnn
python src/train.py --model resnet18  --out runs/resnet18
python src/train.py --model simplecnn --aug robust --out runs/simplecnn_robust
python src/evaluate.py --run runs/simplecnn        # repeat for each run
python src/compare.py --runs runs/simplecnn runs/resnet18 runs/simplecnn_robust --out results
```

Outputs:
- `runs/<run>/` – `config.json`, `history.json` (per-epoch curves), `best.pt`, `metrics.json`,
  confusion matrices, ROC curves, correct / incorrect example grids.
- `results/summary.md` – every table used in the report.
- `results/fig_learning_curves.png`, `fig_robustness_roc_auc.png`, `fig_robustness_f1_fake.png`,
  `fig_modification_examples.png`.

`scripts/smoke_test.sh` checks the whole pipeline in ~2 minutes on CPU using a tiny synthetic
stand-in dataset (no download; its numbers mean nothing).

## 4. Settings (defaults in `src/train.py`)

| | Custom CNN | ResNet-18 |
|---|---|---|
| Optimizer | AdamW, wd 5e-4 | AdamW, wd 1e-4 |
| LR schedule | One-cycle, max 1e-3 | One-cycle, max 3e-4 |
| Epochs / batch | 20 / 256 | 8 / 128 |
| Loss | BCE with logits (1 output, positive = FAKE) | same |
| Model selection | epoch with best validation ROC-AUC | same |

Seed 42 everywhere. Validation = 10 % of the official training set (stratified, group-aware so
identical images stay in one split; training images identical to a test image are removed).
Test modifications (`src/perturb.py`): JPEG quality 90/70/50/30/10, Gaussian blur σ 0.5/1.0/1.5,
Gaussian noise σ 0.02/0.05/0.10 (on [0,1] pixels, fixed seed). Every model sees exactly the same
modified images. GPU training can differ from the reported numbers in the last decimal places
because some cuDNN kernels are non-deterministic.

## 5. Code layout

```
src/prepare_data.py  load images, duplicate checks, train/val split, cache
src/perturb.py       JPEG / blur / noise modifications (test-time and robust augmentation)
src/models.py        SimpleCNN and ResNet18Cifar
src/train.py         training loop, validation-based checkpoint selection
src/evaluate.py      metrics + figures on clean and modified test sets
src/compare.py       cross-model tables and figures for the report
scripts/             download, full run, smoke test
colab_run.ipynb      one-click run on Google Colab
```

## 6. References

- J. J. Bird and A. Lotfi, "CIFAKE: Image Classification and Explainable Identification of
  AI-Generated Synthetic Images," *IEEE Access*, vol. 12, 2024. Dataset on Kaggle (link above).
- A. Krizhevsky, "Learning Multiple Layers of Features from Tiny Images," 2009 (CIFAR-10, the REAL class).
- K. He et al., "Deep Residual Learning for Image Recognition," CVPR 2016. Pretrained weights:
  torchvision `ResNet18_Weights.IMAGENET1K_V1`.
- PyTorch / torchvision, scikit-learn, matplotlib, Pillow. No other external code was used.
